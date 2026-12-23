"""
The railway bed at a bridge (#733).

The bed's height along a line is the ground smoothed over
``RAIL_BED_PROFILE_SIGMA_M`` (``services.road_bed``). A bridge ends a piece of
bed, and at a bridge over water the last metres of it have no ground of their
own (the water and its banks). There the smoothing had the ground on one side
only, and flattened out: on a 2 % grade (Bergensbanen at Reimegrend) the bed
ended 1.3-1.5 m too high above the bridge and as much too low below it. The
deck between was 3.0 and 3.3 m out of level over 40 m, too steep for a main
line, and neither bridge got a span.

* :func:`bridge_ends` finds, for each piece of bed, the bridge at its ends
  and the point on the other side (``railways.bed_features`` stamps it);
* :func:`carry_over_bridges` smooths the pieces on either side of a bridge as
  one line, the gap filled straight from bank to bank, as the deck runs;
* :func:`open_banks` lets the bed run on to the edge of the bank, where the
  deck's end stands, instead of fading out ``ROAD_BED_WATER_FEATHER_M`` short
  of the water. It runs out as far as the ground on the centre line is within
  ``RAIL_BANK_FILL_M`` under the bed; on a bank that falls away to one side
  that side is filled more, to carry the track. Water is never filled.

Pure functions, called from ``road_bed.build_road_bed``.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config.railways import (
    RAIL_BANK_FILL_M,
    RAIL_BANK_SLUMP_M,
    RAIL_BED_MARGIN_M,
    RAIL_BRIDGE_PROP,
)


def _key(coord) -> tuple[float, float]:
    return (round(float(coord[0]), 7), round(float(coord[1]), 7))


def bridge_ends(railways: Optional[dict]) -> dict:
    """``end point -> the bridge's other end`` ([lon, lat]) for the railway
    bridges of ``railways``, the ways of one bridge joined end to end. A
    point where two bridges end (two tracks from one switch) is left out:
    which one carries the line on is not known."""
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge

    lines = []
    for feature in (railways or {}).get("features") or []:
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if props.get("bridge") in (None, "", "no", False) or len(coords) < 2:
            continue
        if props.get("tunnel") not in (None, "", "no", False):
            continue
        lines.append(LineString([(float(c[0]), float(c[1])) for c in coords]))
    if not lines:
        return {}
    merged = linemerge(MultiLineString(lines)) if len(lines) > 1 else lines[0]
    ends: dict = {}
    twice = set()
    for part in (merged.geoms if hasattr(merged, "geoms") else [merged]):
        a, b = list(part.coords[0]), list(part.coords[-1])
        for here, there in ((a, b), (b, a)):
            if _key(here) in ends:
                twice.add(_key(here))
            ends[_key(here)] = there
    return {k: v for k, v in ends.items() if k not in twice}


def _links(pieces) -> dict[tuple[int, int], tuple[int, int]]:
    """``(piece, end) -> (piece, end)`` across each bridge, both ways, where
    the water took the ground from at least one of the two ends. The other
    ends (a bridge over a road, a valley) stand on ground of their own."""
    at: dict = {}
    for index, piece in enumerate(pieces):
        if not piece.rail:
            continue
        coords = piece.feature["geometry"]["coordinates"]
        for end in (0, -1):
            at.setdefault(_key(coords[end]), []).append((index, end))
    links = {}
    for index, piece in enumerate(pieces):
        far = (piece.feature.get("properties") or {}).get(RAIL_BRIDGE_PROP) if piece.rail else None
        for end in (0, -1):
            other = (far or {}).get("start" if end == 0 else "end")
            there = at.get(_key(other), []) if other else []
            if len(there) != 1 or there[0][0] == index:
                continue
            j, far_end = there[0]
            # A bridge that runs off the terrain has no far side.
            if min(piece.weight[end], pieces[j].weight[far_end]) < 1.0:
                if (piece.weight >= 1.0).any() and (pieces[j].weight >= 1.0).any():
                    links[(index, end)] = (j, far_end)
    return {k: v for k, v in links.items() if links.get(v) == k}


def _bank(height, weight, step_m) -> int:
    """How many stations back from the end (the last one) the line's own
    ground begins: the first with full weight that does not lie more than
    ``RAIL_BANK_SLUMP_M`` under the line further back (the valley's side)."""
    good = np.flatnonzero(weight >= 1.0)
    last = int(good[-1])
    back = good[(good <= last - 20.0 / step_m) & (good >= last - 120.0 / step_m)]
    if len(back) >= 10:
        slope, level = np.polyfit(back, height[back], 1)
        on_line = good[height[good] >= slope * good + level - RAIL_BANK_SLUMP_M]
        if len(on_line) and last - on_line[-1] <= 20.0 / step_m:
            last = int(on_line[-1])
    return len(height) - 1 - last


def carry_over_bridges(pieces, sigmas, smooth) -> int:
    """Correct the ``profile`` of the railway pieces that meet a bridge over
    water: smoothed as one line across it. ``sigmas`` in samples, ``smooth``
    is ``road_bed._smooth_along``. What changes is the difference between
    the line smoothed whole and the same pieces smoothed alone, so nothing
    moves further from the bridge than the kernel reaches. Returns the
    number of bridges carried over."""
    links = _links(pieces)
    done: set[int] = set()
    for start in {i for i, _ in links}:
        if start in done:
            continue
        index, end = start, 0
        while (index, end) in links:                     # back to the free end
            index, end = links[(index, end)]
            end = -1 if end == 0 else 0
            if index == start:
                break
        chain, seen = [], set()
        while index not in seen:
            seen.add(index)
            chain.append((index, end == -1))
            leave = 0 if end == -1 else -1
            if (index, leave) not in links:
                break
            index, end = links[(index, leave)]
        done |= seen
        heights, weights, at = [], [], []
        size = 0
        fills = []                                       # (last good, first good)
        for k, (i, flipped) in enumerate(chain):
            p = pieces[i]
            h, w = (p.natural[::-1], p.weight[::-1]) if flipped else (p.natural, p.weight)
            step_m = float(p.s[1] - p.s[0])
            if k:
                q, q_flipped = pieces[chain[k - 1][0]], chain[k - 1][1]
                a, b = (0 if q_flipped else -1), (-1 if flipped else 0)
                gap_m = math.hypot(p.x[b] - q.x[a], p.z[b] - q.z[a])
                n = max(0, int(round(gap_m / step_m)) - 1)
                fills.append((size - 1 - _bank(heights[-1], weights[-1], step_m),
                              size + n + _bank(h[::-1], w[::-1], step_m)))
                heights.append(np.zeros(n))
                weights.append(np.zeros(n))
                size += n
            at.append(size)
            heights.append(h)
            weights.append(w)
            size += len(h)
        height, weight = np.concatenate(heights), np.concatenate(weights)
        for lo, hi in fills:
            height[lo:hi + 1] = np.linspace(height[lo], height[hi], hi - lo + 1)
            weight[lo:hi + 1] = 1.0
        whole, _ = smooth(height, weight, max(sigmas[i] for i, _ in chain))
        for (i, flipped), offset in zip(chain, at):
            p = pieces[i]
            part = whole[offset:offset + len(p.natural)]
            alone, _ = smooth(p.natural, p.weight, sigmas[i])
            p.profile = p.profile + (part[::-1] if flipped else part) - alone
    return len(links) // 2


def open_banks(lay, protect_mask, pieces, shape, size, cell_size_m):
    """``lay`` with the railway bed at full strength on the bank at a bridge
    (:func:`_links`), as far out as the ground is within ``RAIL_BANK_FILL_M``
    under the bed. Water keeps its height. ``lay`` itself when there is
    nothing to open."""
    links = _links(pieces)
    if lay is None or not links:
        return lay
    from scipy.spatial import cKDTree

    rows, cols = shape
    width_m, depth_m = size
    opened = lay.copy()
    for index, end in links:
        p = pieces[index]
        good = np.flatnonzero(p.weight >= 1.0)
        bank = np.arange(good[-1] + 1, len(p.s)) if end else np.arange(good[0] - 1, -1, -1)
        low = np.flatnonzero(p.natural[bank] < p.profile[bank] - RAIL_BANK_FILL_M)
        bank = bank[:low[0]] if len(low) else bank
        bank = bank[p.valid[bank]]
        if not len(bank):
            continue
        reach = p.width / 2.0 + RAIL_BED_MARGIN_M + cell_size_m
        c0, c1 = ((v / width_m * (cols - 1)) for v in (p.x[bank].min() - reach, p.x[bank].max() + reach))
        r0, r1 = (((rows - 1) - v / depth_m * (rows - 1)) for v in (p.z[bank].max() + reach, p.z[bank].min() - reach))
        rr, cc = np.mgrid[max(0, math.floor(r0)):min(rows, math.ceil(r1) + 1),
                          max(0, math.floor(c0)):min(cols, math.ceil(c1) + 1)]
        rr, cc = rr.ravel(), cc.ravel()
        points = np.column_stack([cc * width_m / (cols - 1), ((rows - 1) - rr) * depth_m / (rows - 1)])
        # The cells abreast of the bank only: the nearest station of the whole
        # piece is one of the bank's, and not its outer end's far side.
        dist, near = cKDTree(np.column_stack([p.x, p.z])).query(points)
        out = 1 if end else -1
        tip = bank[-1]
        ax, az = p.x[tip] - p.x[tip - out], p.z[tip] - p.z[tip - out]
        beyond = ((points[:, 0] - p.x[tip]) * ax + (points[:, 1] - p.z[tip]) * az) > 1e-9
        hit = (dist <= reach) & np.isin(near, bank) & ~(beyond & (near == tip))
        if protect_mask is not None:
            hit &= ~np.asarray(protect_mask)[rr, cc].astype(bool)
        opened[rr[hit], cc[hit]] = 1.0
    return opened
