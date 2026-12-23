"""Ways side by side on a quay (#794).

Where a street, its sidewalk and a cycleway run edge to edge along a quay,
the elevation model has no wall: it falls from the top of the quay to the
water over 6-8 m, and each way took the height of the slope under its own
centre line. Stockholm's Munkbroleden got a sidewalk 1 m and a cycleway 2 m
below the street, less than one 2 m cell from its edge. The terrain cannot
hold a wall there, so the higher way's bed stood on the lower one's edge.

Such ways get one height, the higher one's, and the step down is moved to
where the real wall is: the water. ``raise_quay_ways`` lifts the lower way
before the junctions are joined, and lets its bed fill the cells of broad
water its own carriageway hangs over, or it would hang over the slope.

Only a way that has water within ``ROAD_QUAY_WATER_M`` of its edge, and runs
along the other one for ``ROAD_QUAY_RUN_M``, is lifted. A road for cars is
never lifted to a path, and nothing is ever lowered. Without the run and the
water, paths that fork or climb beside a river were lifted too (Lillehammer).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from config.roads import (
    AEROWAY_ROAD_CLASSES,
    ROAD_QUAY_EASE_GRADE,
    ROAD_QUAY_FILL_M,
    ROAD_QUAY_GAP_M,
    ROAD_QUAY_MAX_LIFT_M,
    ROAD_QUAY_RUN_M,
    ROAD_QUAY_WATER_M,
)

_PATHS = frozenset(("footway", "cycleway", "path", "steps", "pedestrian", "bridleway"))
# Two ways run along each other within 20 degrees.
_ALONG = 0.94
# Differences below this are left alone.
_LEAST_M = 0.05
# Water at least about twice this wide is a quay's (a harbour, a lake, a
# river), with the corners and small bays along its shore; a stream is never
# filled.
_BROAD_CELLS = 3


def _highway(piece) -> str:
    return (piece.feature.get("properties") or {}).get("highway") or ""


def _cells(x, z, shape, size):
    rows, cols = shape
    col = np.clip(np.rint(x / size[0] * (cols - 1)).astype(np.intp), 0, cols - 1)
    row = np.clip(np.rint((rows - 1) - z / size[1] * (rows - 1)).astype(np.intp), 0, rows - 1)
    return row, col


def _water_within(piece, at, water, size, cell_m) -> np.ndarray:
    """Which of the stations ``at`` have water within ``ROAD_QUAY_WATER_M``
    of the carriageway's edge."""
    reach = piece.width / 2.0 + ROAD_QUAY_WATER_M
    n = int(np.ceil(reach / cell_m)) + 1
    dr, dc = np.mgrid[-n:n + 1, -n:n + 1]
    disc = np.hypot(dr, dc) * cell_m <= reach
    row, col = _cells(piece.x[at], piece.z[at], water.shape, size)
    rr = np.clip(row[:, None] + dr[disc], 0, water.shape[0] - 1)
    cc = np.clip(col[:, None] + dc[disc], 0, water.shape[1] - 1)
    return water[rr, cc].any(axis=1)


def _heading(piece):
    dx, dz = np.gradient(piece.x), np.gradient(piece.z)
    norm = np.maximum(np.hypot(dx, dz), 1e-9)
    return np.column_stack([dx / norm, dz / norm])


def _abreast(low, up, near, pieces) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The other ways that run along ``pieces[low]`` within
    ``ROAD_QUAY_GAP_M`` of its edge: (way, its stations, the other's station
    abreast of each), one entry per run of ``ROAD_QUAY_RUN_M`` or more. With
    such a run, the streets that only end at this way or cross it are in the
    list too: it meets them at their height, not in a dip between two."""
    piece = pieces[low]
    tree, owner, station, heading = up
    reach = (piece.width + max(p.width for p in pieces)) / 2.0 + ROAD_QUAY_GAP_M
    here = _heading(piece)[near]
    along: dict[int, dict[int, tuple[float, int]]] = {}
    across: dict[int, dict[int, tuple[float, int]]] = {}
    for k, close in enumerate(tree.query_ball_point(
        np.column_stack([piece.x[near], piece.z[near]]), reach,
    )):
        for j in close:
            other = int(owner[j])
            if other == low or (_highway(pieces[other]) in _PATHS and _highway(piece) not in _PATHS):
                continue
            best = along
            if abs(float(here[k] @ heading[j])) < _ALONG:
                if _highway(pieces[other]) in _PATHS:
                    continue
                best = across
            away = float(np.hypot(*(tree.data[j] - (piece.x[near[k]], piece.z[near[k]]))))
            if away >= (piece.width + pieces[other].width) / 2.0 + ROAD_QUAY_GAP_M:
                continue
            seen = best.setdefault(other, {})
            if near[k] not in seen or away < seen[near[k]][0]:
                seen[near[k]] = (away, int(station[j]))
    runs = []
    for other, seen in sorted(along.items()):
        at = np.array(sorted(seen))
        for run in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1):
            abreast = np.array([seen[k][1] for k in run])
            # Counted on the other way: past its end its last station is
            # still near for some metres.
            if np.ptp(pieces[other].s[abreast]) >= ROAD_QUAY_RUN_M:
                runs.append((other, run, abreast))
    if runs:
        for other, seen in sorted(across.items()):
            at = np.array(sorted(seen))
            runs.append((other, at, np.array([seen[k][1] for k in at])))
    return runs


def _eased(s: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """``lift``, let down either side at ``ROAD_QUAY_EASE_GRADE``."""
    fall = ROAD_QUAY_EASE_GRADE * s
    ahead = np.maximum.accumulate(lift + fall) - fall
    behind = np.maximum.accumulate((lift - fall)[::-1])[::-1] + fall
    return np.maximum(ahead, behind)


def _whole(piece, lifted, water, size) -> np.ndarray:
    """The piece's ``valid`` with the gaps in its lifted stretch closed:
    round where the centre line cuts a corner of the water it had no bed, and
    the lifted way dipped there. Not over ``ROAD_QUAY_RUN_M`` of water or
    more: that is a crossing."""
    valid = piece.valid.copy()
    wet = water[_cells(piece.x, piece.z, water.shape, size)]
    step = float(piece.s[1] - piece.s[0])
    gap = np.flatnonzero(~valid)
    for run in np.split(gap, np.flatnonzero(np.diff(gap) > 1) + 1):
        if (
            run.size and run[0] > 0 and run[-1] < len(valid) - 1 and lifted[run].all()
            and wet[run].sum() * step < ROAD_QUAY_RUN_M
        ):
            valid[run] = True
    return valid


def _fill(lay, water, piece, at, size) -> None:
    """Open ``lay`` on the piece's own carriageway round its stations ``at``,
    over dry land and broad water."""
    rows, cols = water.shape
    cell_x, cell_z = size[0] / (cols - 1), size[1] / (rows - 1)
    reach = piece.width / 2.0 + ROAD_QUAY_FILL_M
    row, col = _cells(piece.x[at], piece.z[at], water.shape, size)
    pad = 2 * _BROAD_CELLS + 2 + int(np.ceil(reach / min(cell_x, cell_z)))
    top, left = max(int(row.min()) - pad, 0), max(int(col.min()) - pad, 0)
    window = np.s_[top:int(row.max()) + pad + 1, left:int(col.max()) + pad + 1]
    wet = water[window]
    square = np.ones((3, 3), dtype=bool)
    core = ndimage.binary_erosion(wet, square, iterations=_BROAD_CELLS, border_value=1)
    broad = wet & ndimage.binary_dilation(core, square, iterations=_BROAD_CELLS + 2)
    rr, cc = np.nonzero((lay[window] < 1.0) & (~wet | broad))
    if not rr.size:
        return
    rr, cc = rr + top, cc + left
    away, _ = cKDTree(np.column_stack([piece.x[at], piece.z[at]])).query(
        np.column_stack([cc * cell_x, (rows - 1 - rr) * cell_z]), distance_upper_bound=reach,
    )
    own = np.isfinite(away)
    lay[rr[own], cc[own]] = 1.0


def raise_quay_ways(pieces, keep, lay, water, size, cell_m) -> tuple[Optional[np.ndarray], Optional[dict]]:
    """Lift the lower of the ways that run side by side at the water to the
    higher one's height (``pieces``, their ``profile``). Returns ``lay``,
    opened under the lifted ways in a copy, and the numbers for the stats;
    ``lay`` itself and ``None`` where no way was lifted."""
    if keep is None or water is None or not water.any():
        return lay, None
    near: dict[int, np.ndarray] = {}
    for index, piece in enumerate(pieces):
        if piece.rail or _highway(piece) in AEROWAY_ROAD_CLASSES:
            continue
        at = np.flatnonzero(piece.valid)
        at = at[keep[_cells(piece.x[at], piece.z[at], keep.shape, size)] < 1.0]
        if at.size:
            at = at[_water_within(piece, at, water, size, cell_m)]
        if at.size and piece.s[at[-1]] - piece.s[at[0]] >= ROAD_QUAY_RUN_M:
            near[index] = at
    if not near:
        return lay, None

    # The stations of every road that comes close enough to one of those.
    quay = cKDTree(np.vstack([np.column_stack([pieces[i].x[at], pieces[i].z[at]]) for i, at in near.items()]))
    reach = max(p.width for p in pieces) + ROAD_QUAY_GAP_M
    points, owner, station, heading = [], [], [], []
    for index, piece in enumerate(pieces):
        if piece.rail:
            continue
        at = np.flatnonzero(piece.valid)
        xz = np.column_stack([piece.x[at], piece.z[at]])
        close = np.isfinite(quay.query(xz, distance_upper_bound=reach)[0])
        if close.any():
            points.append(xz[close])
            owner.append(np.full(int(close.sum()), index))
            station.append(at[close])
            heading.append(_heading(piece)[at[close]])
    others = (
        cKDTree(np.vstack(points)), np.concatenate(owner), np.concatenate(station), np.vstack(heading),
    )
    runs = {index: _abreast(index, others, at, pieces) for index, at in near.items()}
    runs = {index: found for index, found in runs.items() if found}

    own = {index: pieces[index].profile for index in runs}
    lift = {index: np.zeros(len(pieces[index].s)) for index in runs}
    # Again for a way beside one that was itself lifted: the street, its
    # sidewalk, the cycleway outside that. Always from the way's own height,
    # or each round would let the lift down once more, and steeper.
    for _ in range(3):
        moved = False
        for index, found in runs.items():
            piece = pieces[index]
            wanted = lift[index].copy()
            for other, at, abreast in found:
                step = pieces[other].profile[abreast] - own[index][at]
                # Further apart than this it is a terrace, not one quay.
                step[step > ROAD_QUAY_MAX_LIFT_M] = 0.0
                wanted[at] = np.maximum(wanted[at], step)
            if (wanted - lift[index]).max() < _LEAST_M:
                continue
            lift[index] = wanted
            piece.profile = own[index] + _eased(piece.s, wanted)
            moved = True
        if not moved:
            break

    raised = {i: pieces[i].profile - own[i] for i in runs}
    raised = {i: change for i, change in raised.items() if change.max() >= _LEAST_M}
    if not raised:
        return lay, None
    lay = lay.copy()
    for index, change in raised.items():
        piece = pieces[index]
        piece.valid = _whole(piece, change > _LEAST_M, water, size)
        at = np.flatnonzero(piece.valid & (change > _LEAST_M))
        at = at[keep[_cells(piece.x[at], piece.z[at], keep.shape, size)] < 1.0]
        if at.size:
            _fill(lay, water, piece, at, size)
    return lay, {
        "ways_raised": len(raised),
        "max_raise_m": round(float(max(change.max() for change in raised.values())), 2),
    }
