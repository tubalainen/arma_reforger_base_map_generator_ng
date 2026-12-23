"""
Culverts under the fills across a road ditch (#334, #627).

Where a mapped way leaves or crosses a rural road, its bed fills the ditch
beside that road (#332). In reality a pipe runs under the fill, so the ditch
drains through it. This module decides where those pipes go, on the finished
ground:

* one ``ROAD_CULVERT_PREFAB`` at each end of a fill, lying along the ditch on
  its bottom, its mouth at the toe of the fill and its other end under it,
  sunk into the ditch bottom far enough for the fill to cover that end (at
  most half the mouth);
* only where the ditch is really there beyond the fill at both ends: the
  ground at the mouth and a little further on lies at least
  ``ROAD_CULVERT_MIN_DITCH_M`` below the road, and the ditch's outer bank
  stands ``ROAD_CULVERT_MIN_BANK_M`` above it (#627: a road on a bank over
  flat land has no ditch). Water, a building, town, a steep slope, another
  road's bed or the end of the road can each leave a fill with no ditch to
  drain, and then it gets no pipe;
* only under a fill (``ROAD_CULVERT_MIN_FILL_M``), never proud of the ground
  over its inner end, and never in the bed of a way.

The fills are ``road_bed._way_crossings`` records (#627), and
``road_bed._entrances`` records where the drawn field and forest entrances
of #334 are switched on (``ROAD_DITCH_CROSSING_EVERY_M``).

Heights come from the terrain as Enfusion builds it from the heightmap
(``forest_planter.TerrainHeights``), so the pipe lies on the ground the
player sees. The prefab is absolute-Y; its origin is at the bottom of the
pipe, a little off the centre of its length (``ROAD_CULVERT_CENTRE_X_M``).
"""

from __future__ import annotations

import math

import numpy as np

from config.buildings import local_to_world
from config.roads import (
    ROAD_CULVERT_CENTRE_X_M,
    ROAD_CULVERT_COVER_M,
    ROAD_CULVERT_DIAMETER_M,
    ROAD_CULVERT_LARGE_CENTRE_X_M,
    ROAD_CULVERT_LARGE_COVER_M,
    ROAD_CULVERT_LARGE_DIAMETER_M,
    ROAD_CULVERT_LARGE_LENGTH_M,
    ROAD_CULVERT_LARGE_MAX_SINK_M,
    ROAD_CULVERT_LARGE_PITCH_M,
    ROAD_CULVERT_LARGE_SINK_M,
    ROAD_CULVERT_LENGTH_M,
    ROAD_CULVERT_MIN_BANK_M,
    ROAD_CULVERT_MIN_DITCH_M,
    ROAD_CULVERT_MIN_FILL_M,
    ROAD_CULVERT_MOUTH_OUT_M,
    ROAD_CULVERT_SINK_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_CROSSING_RAMP_M,
    ROAD_DITCH_CROSSING_WIDTH_M,
    ROAD_DITCH_OUTER_M,
    STREAM_CULVERT_LARGE_HIGHWAYS,
)

# How far past the mouth the ditch must still be there.
_BEYOND_M = 1.5


def culvert_yaw_deg(along_east: float, along_north: float) -> float:
    """The yaw that lays the pipe's own +X axis along ``(east, north)``.

    Enfusion's yaw is the compass bearing of the prefab's local +Z (measured
    for #294); +X then points 90 degrees clockwise of it. So the yaw is the
    bearing of the direction, less 90. Returned in [0, 360).
    """
    bearing = math.degrees(math.atan2(along_east, along_north))
    return (bearing - 90.0) % 360.0


def place_culverts(entrances, heights) -> tuple[list[dict], dict]:
    """The pipes for ``entrances`` (``road_bed._way_crossings`` and
    ``road_bed._entrances`` records) on the ground ``heights``
    (``TerrainHeights``).

    Returns ``(pipes, counts)``. Each pipe is ``{"x", "y", "z", "yaw"}``: the
    prefab's origin in local terrain metres (``y`` absolute) and its yaw in
    degrees. ``counts`` says how many fills got pipes and why the others did
    not: ``in_bed`` (a pipe would lie in a way's bed), ``no_ditch`` (the
    ground at a mouth is not below the road), ``no_bank`` (no outer bank
    there), ``no_fill`` (nothing over the pipe to run under), ``exposed``
    (the pipe would stand out of the ground over its inner end).
    """
    toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
    half = ROAD_CULVERT_LENGTH_M / 2.0
    # From the middle of the ditch bottom to the top of its outer slope.
    bank_out = ROAD_DITCH_BOTTOM_M / 2.0 + ROAD_DITCH_OUTER_M
    pipes: list[dict] = []
    counts = {
        "entrances": 0, "with_pipes": 0, "no_ditch": 0, "off_terrain": 0,
        "way_crossings": 0, "in_bed": 0, "no_bank": 0, "no_fill": 0, "exposed": 0,
    }
    for entrance in entrances or []:
        # Roads run on past the terrain: an entrance off the map is not one.
        if not np.isfinite(heights.at(np.array([entrance["x"]]), np.array([entrance["z"]]))).all():
            continue
        counts["entrances"] += 1
        counts["way_crossings"] += entrance.get("kind") == "way"
        if entrance.get("in_bed"):
            counts["in_bed"] += 1
            continue
        # A drawn entrance's mouth stands a little past the toe of its fill;
        # a way's record says where its bed's toe is.
        mouth_at = float(entrance.get("mouth_m") or toe + ROAD_CULVERT_MOUTH_OUT_M)
        ax, az = entrance["along"]
        side = entrance["side"]
        # Left of the road is where the way along it turns anticlockwise.
        nx, nz = -az * side, ax * side
        px = entrance["x"] + nx * entrance["bottom_m"]
        pz = entrance["z"] + nz * entrance["bottom_m"]
        ends = []
        for k in (1.0, -1.0):
            mouth = (px + ax * k * mouth_at, pz + az * k * mouth_at)
            beyond = (px + ax * k * (mouth_at + _BEYOND_M), pz + az * k * (mouth_at + _BEYOND_M))
            inner = (mouth[0] - ax * k * 2 * half, mouth[1] - az * k * 2 * half)
            centre = (mouth[0] - ax * k * half, mouth[1] - az * k * half)
            # The outer bank, abreast of the mouth and of the point beyond.
            bank = (mouth[0] + nx * bank_out, mouth[1] + nz * bank_out)
            bank_beyond = (beyond[0] + nx * bank_out, beyond[1] + nz * bank_out)
            ends.append((mouth, beyond, inner, centre, bank, bank_beyond))
        xs = [entrance["x"]] + [p[0] for end in ends for p in end]
        zs = [entrance["z"]] + [p[1] for end in ends for p in end]
        ys = heights.at(np.array(xs), np.array(zs))
        if not np.isfinite(ys).all():
            counts["off_terrain"] += 1
            continue
        road = float(ys[0])
        # Per end: the ground at the mouth, beyond it, over the far end, over
        # the middle, and on the outer bank abreast of the first two.
        grounds = ys[1:].reshape(2, 6)
        if (grounds[:, :2] > road - ROAD_CULVERT_MIN_DITCH_M).any():
            counts["no_ditch"] += 1
            continue
        if (grounds[:, 4:6] < grounds[:, :2] + ROAD_CULVERT_MIN_BANK_M).any():
            counts["no_bank"] += 1
            continue
        if (grounds[:, 2] < grounds[:, 0] + ROAD_CULVERT_MIN_FILL_M).any():
            counts["no_fill"] += 1
            continue
        yaw = culvert_yaw_deg(ax, az)
        # The origin, from the centre of the pipe's length.
        off_e, off_n = local_to_world(ROAD_CULVERT_CENTRE_X_M, 0.0, yaw)
        pair = []
        for end, ground in zip(ends, grounds):
            at_mouth, over_end = float(ground[0]), float(ground[2])
            bottom = min(
                at_mouth - ROAD_CULVERT_SINK_M,
                over_end - ROAD_CULVERT_DIAMETER_M - ROAD_CULVERT_COVER_M,
            )
            bottom = max(bottom, at_mouth - ROAD_CULVERT_DIAMETER_M / 2.0)
            if bottom + ROAD_CULVERT_DIAMETER_M > over_end:
                pair = []
                break
            centre = end[3]
            pair.append({
                "x": centre[0] - off_e,
                "y": bottom,
                "z": centre[1] - off_n,
                "yaw": yaw,
                "kind": entrance.get("kind", "entrance"),
            })
        if not pair:
            counts["exposed"] += 1
            continue
        pipes.extend(pair)
        counts["with_pipes"] += 1
    return pipes, counts


# Stream crossings (#336). A chain reaches no further from the road than
# this on either side: a stretch OSM puts under ground for longer (a stream
# piped under a town) comes out far from the road, and the chain ends,
# buried, here.
STREAM_CULVERT_MAX_REACH_M = 20.0
# A mouth is open where the ground there lies this far below the mean of the
# ground either side of the stream (a channel); elsewhere the end is buried.
STREAM_CULVERT_CHANNEL_M = 0.2
# Where the banks are read: past the carved channel and its banks (#304:
# FLOW_BANK_PX on the 2 m grid).
_BANK_M = 6.0
# #634: the water runs this far into each open mouth of a large chain.
STREAM_CULVERT_LARGE_WATER_IN_M = 1.5
# A pipe whose centre lies this close to one already laid, along the same
# line, is the same pipe: two crossings of one stream close together.
_SAME_PIPE_M = 3.0
# #664: a large chain ends at the foot of the embankment's slope, where the
# ground along the stream first stands this far above the bed in front of
# it (read from the end ``stream_chain_ends`` gives, inwards). The chain
# from the road's width alone ran 1.9 m (median, SE_59N_15E) past the foot
# at each end, 4.1 m of 2 m pipe with no ground over it.
STREAM_CULVERT_LARGE_TOE_RISE_M = 0.3
_TOE_STEP_M = 0.1
# The bed in front of a mouth is the lowest ground over this far outside it.
_BED_OUT_M = 2.0
# #686: an open end that stands on the embankment's slope (its embankment
# wider than the road's width and shoulder give) moves out along the stream
# to the slope's foot, looked for this far past it and never past
# STREAM_CULVERT_MAX_REACH_M from the crossing. SE_59N_15E's Culvert_SE_048
# ended 2.5 m up such a slope, its mouth over the water and the stream's
# water tapered out 3 m short of it.
_FOOT_OUT_M = 6.0
# #664: the stream is this wide at a large pipe's mouth, its bed and its
# water alike, and widens away from it by RIVER_WIDTH_RAMP_SHARE (0.5 m a
# metre, the most a river's width may change) until it is as wide as it was
# carved: a 4.5 m stream starts to narrow 4 m before the mouth, a 7 m one
# 9 m before, one of 2.5 m or less not at all. It was a 6 m bed with 7 m
# of water cut straight across at a 2 m pipe.
STREAM_CULVERT_LARGE_MOUTH_WIDTH_M = 2.5
# The ground beside the narrowed bed stands this far above the water at the
# mouth (the pipe's crown is about 0.55 m above it), falling to the level
# the channel was carved under over STREAM_CULVERT_LARGE_BANK_TAPER_M.
STREAM_CULVERT_LARGE_BANK_M = 0.5
STREAM_CULVERT_LARGE_BANK_TAPER_M = 4.0
# #667: the narrowed bed's sides. From the rule's width the ground rises
# this much a metre outwards, up to the bank's height, and falls as much a
# metre inwards, down to the bed as it was carved. A bed kept at its full
# depth right up to its edge put the waterline wherever the next vertex out
# lay, up to 1.6 m outside the rule's width on the 2 m mesh and so outside
# the water's edge (0.55 m in the air at the worst); with sloped sides every
# vertex lies on one section, and the ground crosses the water's level near
# the rule's width whichever way the stream runs over the mesh.
STREAM_CULVERT_LARGE_SIDE_SLOPE = 0.5
# The least water over the bed's middle. The terrain's cells are split on
# their NW-SE diagonal, so across a stream running NE-SW the ground between
# two vertices half a cell's diagonal either side of its middle is their
# mean: a bed narrower than that diagonal plus this depth's reach up the
# side slope is a dam there. On a 2 m mesh that is 3.4 m, and the bed at the
# mouth is that wide where the rule's STREAM_CULVERT_LARGE_MOUTH_WIDTH_M is
# less (``large_mouth_width_m``).
STREAM_CULVERT_LARGE_MIN_DEPTH_M = 0.15
# The bank beside the bed is still this high where the narrowing ends
# (it was RIVER_SURFACE_BELOW_LEVEL_M, 0.15 m: lower than the ground the
# side slope reaches at the water's edge, so the edge stood in the air).
STREAM_CULVERT_LARGE_BANK_END_M = 0.3
# #667: the water lies on the stream's own line, which the pipes lie on
# (the carve and the crossings share the vertex rule since #684), this far out from the mouth; from
# there it may move over to the middle between its banks at its usual rate
# (river_water.plan_river_water).
STREAM_CULVERT_LARGE_ON_AXIS_M = 2.0
# The narrowed bed runs on this far past the water's end inside the mouth.
_MOUTH_IN_M = 2.0
# A carved line within this of a mouth is the stream's own.
_OWN_LINE_M = 1.0
# The stream's own line is looked for this far to either side of the pipe's
# axis (the axis runs straight on where the crossing's record of the line
# ends).
_MOUTH_BED_SEARCH_M = 3.0
# Ground this much deeper under the water than the carved bed is still bed.
_MOUTH_BED_SLACK_M = 0.3


def large_mouth_width_m(out_m, cell_m: float):
    """How wide the stream's bed is ``out_m`` metres outside a large pipe's
    open mouth (negative: inside it) on a mesh of ``cell_m`` cells:
    ``STREAM_CULVERT_LARGE_MOUTH_WIDTH_M`` at the mouth and
    ``RIVER_WIDTH_RAMP_SHARE`` wider for every metre away from it (#664),
    and never narrower than the mesh can hold with water over its middle
    (#667, ``STREAM_CULVERT_LARGE_MIN_DEPTH_M``). The bed is narrowed to it
    (``narrow_large_mouths``) and the water written to it
    (``river_water.plan_river_water``)."""
    from config.rivers import RIVER_WIDTH_RAMP_SHARE

    least = math.sqrt(2.0) * float(cell_m) + (
        2.0 * STREAM_CULVERT_LARGE_MIN_DEPTH_M / STREAM_CULVERT_LARGE_SIDE_SLOPE)
    rule = STREAM_CULVERT_LARGE_MOUTH_WIDTH_M + RIVER_WIDTH_RAMP_SHARE * np.maximum(out_m, 0.0)
    return np.maximum(rule, least)


def stream_chain_ends(crossing: dict) -> tuple[float, float, int, bool]:
    """Where the chain of pipes at ``crossing`` ends, along the stream from
    the crossing point: ``(back, ahead, pipes, too_far)``. ``back`` and
    ``ahead`` are metres against and along ``water_dir`` (both positive),
    ``pipes`` the pipes in the chain, ``too_far`` how many of the two sides
    were cut at ``STREAM_CULVERT_MAX_REACH_M``.

    On each side the chain reaches ``ROAD_CULVERT_MOUTH_OUT_M`` past the toe
    of the embankment (the bed and its shoulder, further where the road
    crosses at a slant), or the end of a stretch OSM puts under ground
    (``covered_m``), whichever is further; whole pipes, the slack spread
    over both ends. The stream's water ends at these two mouths (#628)."""
    from config.roads import (
        ROAD_BED_SHOULDER_M,
        STREAM_CULVERT_NARROW_HIGHWAYS,
        STREAM_CULVERT_NARROW_MOUTH_OUT_M,
    )

    sin = max(math.sin(math.radians(crossing["angle_deg"])), 1e-3)
    if crossing.get("highway") in STREAM_CULVERT_NARROW_HIGHWAYS:
        # #627 (D4): as long as the way's own bed, laid with no shoulder
        # over the channel (stream_crossings.crossing_open_mask).
        reach = crossing["road_half_m"] / sin + STREAM_CULVERT_NARROW_MOUTH_OUT_M
    else:
        reach = (crossing["road_half_m"] + ROAD_BED_SHOULDER_M) / sin + ROAD_CULVERT_MOUTH_OUT_M
    sides = []
    too_far = 0
    for covered in crossing.get("covered_m") or (0.0, 0.0):
        out = max(reach, float(covered))
        if out > STREAM_CULVERT_MAX_REACH_M:
            too_far += 1
            out = max(STREAM_CULVERT_MAX_REACH_M, min(reach, 2 * STREAM_CULVERT_MAX_REACH_M))
        sides.append(out)
    back, ahead = sides
    n = max(1, math.ceil((back + ahead) / ROAD_CULVERT_LENGTH_M - 1e-9))
    if crossing.get("highway") in STREAM_CULVERT_NARROW_HIGHWAYS and not too_far and not any(
        crossing.get("covered_m") or (0.0, 0.0)
    ):
        # Whole pipes no longer than they must be: past the bed by a little
        # (a driveway's neighbour may lie a few metres on), never more than
        # STREAM_CULVERT_NARROW_MOUTH_OUT_M a side.
        bed = 2.0 * crossing["road_half_m"] / sin + 1.0
        n = max(1, min(n, math.ceil(bed / ROAD_CULVERT_LENGTH_M - 1e-9)))
    # Spread the slack over both ends.
    slack = (n * ROAD_CULVERT_LENGTH_M - back - ahead) / 2.0
    return back + slack, ahead + slack, n, too_far


def chain_path(crossing: dict):
    """``(points, directions)``: two functions of the distance from the
    crossing along the stream (negative against ``water_dir``) giving the
    local x/z there and the stream's unit direction (#627: the chain follows
    the stream). Along the stream's own line where the record carries one
    (``water_line``, the crossing ``water_at_m`` along it), straight on past
    its ends; straight along ``water_dir`` where it does not."""
    x0, z0 = float(crossing["x"]), float(crossing["z"])
    wx, wz = (float(v) for v in crossing["water_dir"])
    line = crossing.get("water_line")
    if line is None or len(line) < 2:
        def straight(s):
            s = np.asarray(s, dtype=np.float64)
            return np.stack([x0 + wx * s, z0 + wz * s], axis=-1)

        def heading(s):
            s = np.asarray(s, dtype=np.float64)
            return np.broadcast_to(np.array([wx, wz]), s.shape + (2,)).copy()

        return straight, heading
    pts = np.asarray(line, dtype=np.float64)
    # Repeated points carry no direction.
    step = np.hypot(*np.diff(pts, axis=0).T)
    pts = pts[np.concatenate([[True], step > 1e-6])]
    if len(pts) < 2:
        return chain_path({**crossing, "water_line": None})
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    starts = pts[:-1]
    unit = seg / seg_len[:, None]
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    at = float(crossing.get("water_at_m") or 0.0)

    def _index(s):
        t = np.asarray(s, dtype=np.float64) + at
        i = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(seg_len) - 1)
        return t, i

    def points(s):
        t, i = _index(s)
        return starts[i] + unit[i] * (t - cum[i])[..., None]

    def directions(s):
        _t, i = _index(s)
        return unit[i]

    return points, directions


def _mouths(crossing, heights, point_at, dir_at, ends):
    """``(mouth, is_open)``: the ground at each end of the chain and either
    side of it (``(2, 3)``: the end, then its banks), and whether each end
    lies open in the stream's channel."""
    x0, z0 = crossing["x"], crossing["z"]
    end_xz = point_at(ends)
    end_dir = dir_at(ends)
    # Ground at the two ends and either side of each (the banks).
    banks = np.concatenate([
        end_xz[:, None, :] + np.array([0.0, -_BANK_M, _BANK_M])[None, :, None]
        * np.stack([-end_dir[:, 1], end_dir[:, 0]], axis=-1)[:, None, :],
    ]).reshape(-1, 2)
    mouth = heights.at(banks[:, 0], banks[:, 1])
    if not np.isfinite(mouth).all():
        # Clamp to what the terrain has; a crossing is kept inside it.
        mouth = np.where(np.isfinite(mouth), mouth, np.nanmin(mouth) if np.isfinite(mouth).any() else 0.0)
    mouth = mouth.reshape(2, 3)
    # Against the mean of the banks: on a hillside the bank below the
    # stream may lie lower than its bed.
    is_open = mouth[:, 0] <= mouth[:, 1:].mean(axis=1) - STREAM_CULVERT_CHANNEL_M
    below = crossing.get("mouth_below_road_m")
    if below is not None:
        # A ditch between fields (#488) ends in the road's own ditches,
        # which run along the banks: its mouth is open where it lies in
        # a ditch below the road, as an entrance's pipe (#334).
        road_y = heights.at(np.array([x0]), np.array([z0]))[0]
        if np.isfinite(road_y):
            is_open = mouth[:, 0] <= road_y - float(below)
    return mouth, is_open


def _bed_levels(heights, point_at, ends) -> np.ndarray:
    """The bed in front of each end of a chain: the lowest ground along the
    stream over the first ``_BED_OUT_M`` outside it. The ground at the end
    itself is no measure of it: at the foot of the slope it is already
    rising."""
    out = np.empty(2)
    for k, sign in ((0, -1.0), (1, 1.0)):
        xz = point_at(ends[k] + sign * np.arange(0.0, _BED_OUT_M + 1e-9, 0.25))
        ground = heights.at(xz[:, 0], xz[:, 1])
        out[k] = np.nanmin(ground) if np.isfinite(ground).any() else np.nan
    return out


def _large_ends(crossing, heights, point_at, dir_at, level_at=None):
    """``(ends, bed, is_open)`` of a chain of ``ROAD_CULVERT_LARGE_PREFAB``
    at ``crossing``: where it ends along the stream (against ``water_dir``
    negative), the bed in front of each end (the ground at a buried one),
    and whether the end lies open in the stream's channel (``_mouths``, at
    the end ``stream_chain_ends`` gives).

    #664: an open end lies at the foot of the embankment's slope, where the
    ground along the stream first stands ``STREAM_CULVERT_LARGE_TOE_RISE_M``
    above the bed, walking in from the end ``stream_chain_ends`` gives:
    never further out than that end, never inside the road's own width.
    ``_large_chain`` takes up any length in its joint under the road, so the
    mouth lies at the foot itself. Where the bed runs level right up to the
    road the end lies at the road's edge. A buried end and one OSM puts
    under ground (``covered_m``) stay where they were.

    #667: with ``level_at`` (the water's level at local x/z points, from the
    carve's profiles) the rise is read against that level, not against the
    bed's height in front of the old end. A stream that falls steeply (one
    in ten at ``Culvert_SW_057``) rises that 0.3 m along its own bed, and
    the mouth then lay 1.5 m outside the slope's foot, the pipe free on the
    bank. The bed is then the lowest ground in front of the end found.

    ``crossing["large_mouths"]`` (``narrow_large_mouths``, which read all
    three on the ground before it narrowed the bed) is taken as it is."""
    recorded = crossing.get("large_mouths")
    if recorded is not None:
        back, ahead = recorded["ends_m"]
        return (
            np.array([-float(back), float(ahead)]),
            np.array(recorded["bed_y"], dtype=np.float64),
            np.array(recorded["open"], dtype=bool),
        )
    back, ahead, _n, too_far = stream_chain_ends(crossing)
    geo = np.array([-back, ahead])
    mouth, is_open = _mouths(crossing, heights, point_at, dir_at, geo)
    bed = _bed_levels(heights, point_at, geo)
    bed = np.where(is_open & np.isfinite(bed), bed, mouth[:, 0])
    ends = geo.copy()
    covered = crossing.get("covered_m") or (0.0, 0.0)
    sin = max(math.sin(math.radians(crossing.get("angle_deg") or 90.0)), 1e-3)
    least = float(crossing["road_half_m"]) / sin
    for k, sign in ((0, -1.0), (1, 1.0)):
        if not is_open[k] or too_far or covered[k] or least >= abs(geo[k]):
            continue
        if level_at is not None:
            foot = _slope_foot(heights, point_at, level_at, abs(geo[k]), sign)
            if foot is not None:
                ends[k] = sign * foot
                continue
        s = np.append(np.arange(abs(geo[k]), least, -_TOE_STEP_M), least)
        xz = point_at(sign * s)
        ground = heights.at(xz[:, 0], xz[:, 1])
        floor = bed[k]
        if level_at is not None:
            # Both as depths under the water: the stream's own fall is out.
            front = point_at(geo[k] + sign * np.arange(0.0, _BED_OUT_M + 1e-9, 0.25))
            under = heights.at(front[:, 0], front[:, 1]) - level_at(front)
            if np.isfinite(under).any():
                ground = ground - level_at(xz)
                floor = float(np.nanmin(under))
        high = np.flatnonzero(ground >= floor + STREAM_CULVERT_LARGE_TOE_RISE_M)
        if not len(high):
            # The bed runs level right up to the road: its own width.
            ends[k] = sign * least
        elif high[0] > 0:
            # (0: the end lies on the slope already, and stays.)
            ends[k] = sign * s[high[0]]
    if level_at is not None:
        moved = is_open & (ends != geo)
        if moved.any():
            at_end = _bed_levels(heights, point_at, ends)
            bed = np.where(moved & np.isfinite(at_end), at_end, bed)
    return ends, bed, is_open


def _slope_foot(heights, point_at, level_at, at: float, sign: float) -> float | None:
    """#686: where an open end ``at`` metres from the crossing (on the side
    ``sign``) that stands on the embankment's slope reaches its foot, walking
    out along the stream: the first point whose ground, as a depth under the
    water's level, lies within ``STREAM_CULVERT_LARGE_TOE_RISE_M`` of the
    lowest ground over the next ``_FOOT_OUT_M``. None where the end is not on
    the slope (its own ground is that near the bed already) or no foot lies
    within ``STREAM_CULVERT_MAX_REACH_M`` of the crossing."""
    reach = min(_FOOT_OUT_M, STREAM_CULVERT_MAX_REACH_M - at)
    if reach <= _TOE_STEP_M:
        return None
    s = at + np.arange(0.0, reach + 1e-9, _TOE_STEP_M)
    xz = point_at(sign * s)
    under = heights.at(xz[:, 0], xz[:, 1]) - level_at(xz)
    if not np.isfinite(under).all():
        return None
    # On the slope as ``_large_ends`` reads it: the end stands the toe's
    # rise over the ground in the first ``_BED_OUT_M`` in front of it.
    front = under[: int(round(_BED_OUT_M / _TOE_STEP_M)) + 1]
    if under[0] < float(front.min()) + STREAM_CULVERT_LARGE_TOE_RISE_M:
        return None
    near = np.flatnonzero(under < float(under.min()) + STREAM_CULVERT_LARGE_TOE_RISE_M)
    if not len(near) or near[0] == 0:
        return None
    return float(s[near[0]])


def shift_large_mouths(crossings, datum: float) -> None:
    """The beds ``narrow_large_mouths`` recorded, moved with the ground when
    its datum moves down by ``datum`` (the heightmap's re-datum)."""
    for c in crossings or ():
        recorded = c.get("large_mouths")
        if recorded is not None and datum:
            recorded["bed_y"] = tuple(float(y) - float(datum) for y in recorded["bed_y"])


def _stream_offset(chain: dict, other: dict) -> tuple[float, float] | None:
    """#725: where ``other``'s crossing lies along the stream from
    ``chain``'s, and whether its ``water_dir`` runs the same way (1.0) or
    against it (-1.0): a distance ``s`` from the other crossing is
    ``offset + sign * s`` from this one. None where the two chains do not lie
    on one line (another stream, or a branch that leaves it)."""
    from shapely.geometry import LineString, Point

    c, o = chain["crossing"], other["crossing"]
    line = c.get("water_line")
    if line is not None and len(line) >= 2:
        at = float(c.get("water_at_m") or 0.0)
    else:
        at = 2.0 * STREAM_CULVERT_MAX_REACH_M
        line = chain["point_at"](np.array([-at, at]))
    path = LineString(line)
    point = Point(float(o["x"]), float(o["z"]))
    if path.distance(point) > _OWN_LINE_M:
        return None
    offset = float(path.project(point)) - at
    same = float(np.dot(chain["dir_at"](np.array([offset]))[0], other["dir_at"](np.array([0.0]))[0]))
    sign = 1.0 if same >= 0.0 else -1.0
    # On the same line as far as the other chain reaches, not only here.
    apart = other["point_at"](other["ends"]) - chain["point_at"](offset + sign * other["ends"])
    if np.hypot(apart[:, 0], apart[:, 1]).max() > _OWN_LINE_M:
        return None
    return offset, sign


def _join_large_chains(chains: list[dict], heights) -> int:
    """#725: one chain where the chains of ``ROAD_CULVERT_LARGE_PREFAB`` at
    two or more crossings of one stream meet or overlap along it.

    The two carriageways of a motorway cross a stream 8 m apart, and each
    crossing's chain ends under the other carriageway's embankment. That end
    is buried, right under the road's surface; the pieces of the second chain
    that lay on the first were left out, and what was left of it met the
    first 2.3 m lower (SE_59N_15E, ``Culvert_NW_050`` and ``NW_061``).

    ``chains``: per crossing with room for the large pipe ``crossing``,
    ``point_at``, ``dir_at``, ``ends``, ``bed`` and ``open`` (``_large_ends``).
    Every crossing of a joined chain is given the same ``large_mouths``, told
    from its own place on the stream: the outermost end on either side, with
    its bed and whether it is open, and every road over the chain
    (``roads_m``: from, middle, to), which all must cover it. So the pipes,
    the stream's bed and its water read one chain at each of them. All but
    the first say ``shared``: their pipes are the first one's. Chains that
    would leave no room for the pipe as one stay as they were. Returns the
    number of joined chains."""
    links: dict[int, list[tuple[int, float, float]]] = {}
    for i, a in enumerate(chains):
        for j in range(i + 1, len(chains)):
            b = chains[j]
            reach = float(np.abs(a["ends"]).max() + np.abs(b["ends"]).max())
            if math.hypot(a["crossing"]["x"] - b["crossing"]["x"],
                          a["crossing"]["z"] - b["crossing"]["z"]) > reach:
                continue
            place = _stream_offset(a, b)
            if place is None:
                continue
            offset, sign = place
            span = np.sort(offset + sign * b["ends"])
            if span[0] > a["ends"][1] or span[1] < a["ends"][0]:
                continue
            links.setdefault(i, []).append((j, offset, sign))
            links.setdefault(j, []).append((i, -sign * offset, sign))
    joined = 0
    seen: set[int] = set()
    for first in sorted(links):
        if first in seen:
            continue
        # Every chain of the group, told from the first one's crossing.
        places = {first: (0.0, 1.0)}
        queue = [first]
        while queue:
            i = queue.pop()
            offset, sign = places[i]
            for j, step, turn in links[i]:
                if j not in places:
                    places[j] = (offset + sign * step, sign * turn)
                    queue.append(j)
        seen.update(places)
        ends, roads = [], []
        for i, (offset, sign) in places.items():
            chain = chains[i]
            ends.extend(
                (offset + sign * float(chain["ends"][k]), float(chain["bed"][k]), bool(chain["open"][k]))
                for k in (0, 1)
            )
            edge = _road_edge_m(chain["crossing"])
            roads.append((offset - edge, offset, offset + edge))
        outer = (min(ends, key=lambda e: e[0]), max(ends, key=lambda e: e[0]))
        records = {}
        for i, (offset, sign) in places.items():
            # From the first crossing's distances to this one's.
            west, east = outer if sign > 0 else outer[::-1]
            records[i] = {
                "ends_m": (-sign * (west[0] - offset), sign * (east[0] - offset)),
                "bed_y": (west[1], east[1]),
                "open": (west[2], east[2]),
                "roads_m": [tuple(sign * (s - offset) for s in road) for road in roads],
                "shared": i != first,
            }
        lead = {**chains[first]["crossing"], "large_mouths": records[first]}
        point_at, dir_at = chains[first]["point_at"], chains[first]["dir_at"]
        if _large_chain(lead, heights, point_at, *_large_ends(lead, heights, point_at, dir_at)) is None:
            continue
        for i, record in records.items():
            chains[i]["crossing"]["large_mouths"] = record
        joined += 1
    return joined


def _large_chain_at(crossing: dict, heights) -> dict | None:
    """The large chain at ``crossing`` as ``_join_large_chains`` takes it;
    None where the road over it leaves no room."""
    point_at, dir_at = chain_path(crossing)
    ends, bed, is_open = _large_ends(crossing, heights, point_at, dir_at)
    if _large_chain(crossing, heights, point_at, ends, bed, is_open) is None:
        return None
    return {"crossing": crossing, "point_at": point_at, "dir_at": dir_at,
            "ends": ends, "bed": bed, "open": is_open}


def _large_plan(crossing: dict, heights):
    """``(ends, is_open)`` of the chain of ``ROAD_CULVERT_LARGE_PREFAB`` laid
    at ``crossing`` on the ground ``heights``; None where it gets the small
    pipe (``_large_pipe_fits``, or no room under the road)."""
    if heights is None or not _large_pipe_fits(crossing):
        return None
    point_at, dir_at = chain_path(crossing)
    ends, bed, is_open = _large_ends(crossing, heights, point_at, dir_at)
    if _large_chain(crossing, heights, point_at, ends, bed, is_open) is None:
        return None
    return ends, is_open


def stream_large_mouths(crossing: dict, heights=None) -> tuple[float | None, float | None]:
    """The open mouths of the chain of ``ROAD_CULVERT_LARGE_PREFAB`` at
    ``crossing``, metres against and along ``water_dir`` from it; None for a
    side with none (a buried end, a small pipe). The stream narrows to
    ``STREAM_CULVERT_LARGE_MOUTH_WIDTH_M`` at each (#664)."""
    plan = _large_plan(crossing, heights)
    if plan is None:
        return None, None
    ends, is_open = plan
    return (float(-ends[0]) if is_open[0] else None), (float(ends[1]) if is_open[1] else None)


def stream_water_ends(crossing: dict, heights=None) -> tuple[float, float]:
    """Where the stream's water ends at ``crossing``, against and along
    ``water_dir`` from it (both positive): at the chain's ends
    (``stream_chain_ends``). At a chain of ``ROAD_CULVERT_LARGE_PREFAB``
    (#634), at its own ends (``_large_ends``: the foot of the slope, #664)
    and ``STREAM_CULVERT_LARGE_WATER_IN_M`` into each open mouth: its
    straight end then lies in the 1.59 m bore, under the crown, instead of
    in front of a dry mouth. ``heights``: the finished ground
    (``TerrainHeights``); without it, at the chain's ends."""
    back, ahead, _n, _far = stream_chain_ends(crossing)
    plan = _large_plan(crossing, heights)
    if plan is None:
        return back, ahead
    ends, is_open = plan
    into = STREAM_CULVERT_LARGE_WATER_IN_M
    return (
        float(-ends[0]) - (into if is_open[0] else 0.0),
        float(ends[1]) - (into if is_open[1] else 0.0),
    )


def _large_pipe_fits(crossing: dict) -> bool:
    """Whether the stream at ``crossing`` gets ``ROAD_CULVERT_LARGE_PREFAB``
    by its water and its road (#634, D5): a stream, open, under a real road."""
    return (
        crossing.get("water_type") == "stream"
        and not crossing.get("covered")
        and crossing.get("highway") in STREAM_CULVERT_LARGE_HIGHWAYS
    )


def place_stream_culverts(crossings, heights) -> tuple[list[dict], dict]:
    """The pipes under the roads at ``crossings``
    (``stream_crossings.find_stream_crossings`` records) on the ground
    ``heights`` (``TerrainHeights``), after the road bed was laid over them.

    Every crossing gets a chain of pipes end to end along the stream (the
    owner's choice on #336), following its line (#627): from one end
    ``stream_chain_ends`` gives to the other, where the stream's water ends
    (#628). Every pipe lies level.

    The size (#634, the owner's D5 and D6): a stream under a real road
    (``STREAM_CULVERT_LARGE_HIGHWAYS``) gets ``ROAD_CULVERT_LARGE_PREFAB``,
    set ``ROAD_CULVERT_LARGE_SINK_M`` into the bed at an open mouth and
    deeper, down to ``ROAD_CULVERT_LARGE_MAX_SINK_M``, where the road over it
    would not cover it by ``ROAD_CULVERT_LARGE_COVER_M``. Where even that
    does not fit, and under every other way, over ditches and drains, the
    chain is ``ROAD_CULVERT_PREFAB``.

    An end is open where it lies in the stream's channel: the bottom there is
    the sink into the bed, never more than half the mouth below it (small
    pipe). An end on level ground (a stretch under ground running on, a
    stream not carved there) is buried. In between, the bottoms run straight
    from one end to the other, and the small pipe lies lower where the ground
    over it would not cover it by ``ROAD_CULVERT_COVER_M``. Under the way
    the cover wins over an open mouth (#648): the end piece sinks deeper
    and its mouth half drowns (counted as ``cover_over_mouth``).

    The road bed was laid over each crossing, and an embankment with no pipe
    in it would be a dam, so none is left without. Where two crossings of one
    stream lie close together their chains overlap; a pipe already laid is
    not laid twice. Large chains that meet are laid as one
    (``_join_large_chains``, #725). Returns ``(pipes, counts)``, the pipes as
    ``place_culverts`` gives them, a large one with ``"size": "large"``.
    """
    pipes: list[dict] = []
    laid: list[tuple[float, float, float, float]] = []
    counts = {
        "crossings": 0, "crossings_with_pipes": 0, "stream_pipes": 0, "covered": 0,
        "open_mouths": 0, "buried_ends": 0, "too_far": 0, "shared_pipes": 0,
        "large_chains": 0, "large_pipes": 0, "large_no_room": 0,
        # #725: crossings whose pipes are another crossing's large chain.
        "large_joined": 0,
        # #648: chains of small pipes laid deeper for the way's cover than
        # their open mouth would sit.
        "cover_over_mouth": 0,
    }
    # #725: chains that meet are one. ``narrow_large_mouths`` has joined the
    # ones it recorded; the others are joined here, on records of their own.
    crossings = [c if c.get("large_mouths") is not None else dict(c) for c in crossings or []]
    _join_large_chains([
        chain for chain in (
            _large_chain_at(c, heights) for c in crossings
            if _large_pipe_fits(c) and c.get("large_mouths") is None
        ) if chain is not None
    ], heights)
    # The large chains first: a small one on the same stream (a track beside
    # the road) is then not laid inside the large pipe's bore.
    for crossing in sorted(crossings, key=lambda c: not _large_pipe_fits(c)):
        counts["crossings"] += 1
        counts["covered"] += bool(crossing.get("covered"))
        x0, z0 = crossing["x"], crossing["z"]
        back, ahead, n, too_far = stream_chain_ends(crossing)
        counts["too_far"] += too_far
        point_at, dir_at = chain_path(crossing)
        ends = np.array([-back, ahead])
        mouth, is_open = _mouths(crossing, heights, point_at, dir_at, ends)

        chain = None
        if _large_pipe_fits(crossing):
            # #664: its own ends, at the foot of the slope.
            l_ends, l_bed, l_open = _large_ends(crossing, heights, point_at, dir_at)
            chain = _large_chain(crossing, heights, point_at, l_ends, l_bed, l_open)
            if chain is None:
                counts["large_no_room"] += 1
            elif (crossing.get("large_mouths") or {}).get("shared"):
                # #725: laid at the first crossing of the joined chain.
                counts["large_joined"] += 1
                counts["crossings_with_pipes"] += 1
                continue
            else:
                counts["large_chains"] += 1
                is_open = l_open
        if chain is None:
            chain = _small_chain(heights, point_at, ends, n, mouth, is_open, crossing)
        counts["open_mouths"] += int(is_open.sum())
        counts["cover_over_mouth"] += int(any(piece.get("cover_won") for piece in chain))
        counts["buried_ends"] += int((~is_open).sum())
        mine: list[tuple[float, float, float, float]] = []
        for piece in chain:
            cx, cz, yaw = piece["cx"], piece["cz"], piece["yaw"]
            half = (ROAD_CULVERT_LARGE_LENGTH_M if piece.get("size") == "large"
                    else ROAD_CULVERT_LENGTH_M) / 2.0
            # The same pipe: close along the same line; a piece of another
            # size, anywhere along the one laid.
            if any(
                math.hypot(lx - cx, lz - cz) < (_SAME_PIPE_M if lh == half else lh + half)
                and min(abs(ly - yaw) % 180.0, 180.0 - abs(ly - yaw) % 180.0) < 15.0
                for lx, lz, ly, lh in laid
            ):
                counts["shared_pipes"] += 1
                continue
            mine.append((cx, cz, yaw, half))
            large = piece.get("size") == "large"
            off_e, off_n = local_to_world(
                ROAD_CULVERT_LARGE_CENTRE_X_M if large else ROAD_CULVERT_CENTRE_X_M, 0.0, yaw,
            )
            pipe = {"x": cx - off_e, "y": piece["y"], "z": cz - off_n, "yaw": yaw}
            if large:
                pipe["size"] = "large"
                counts["large_pipes"] += 1
            pipes.append(pipe)
        laid.extend(mine)
        counts["crossings_with_pipes"] += 1
    counts["stream_pipes"] = len(pipes)
    return pipes, counts


def _pieces(point_at, centres, half_len):
    """The pieces of a chain with their centres at ``centres`` (distances
    along the stream): each lies on the chord between the stream's points
    ``half_len`` either side, so a bend is followed piece by piece."""
    a = point_at(centres - half_len)
    b = point_at(centres + half_len)
    mid = (a + b) / 2.0
    d = b - a
    return a, mid, b, d


def _small_chain(heights, point_at, ends, n, mouth, is_open, crossing=None) -> list[dict]:
    """The chain of ``ROAD_CULVERT_PREFAB`` (``place_stream_culverts``).

    #648: an open end is raised to at most half its mouth below the bed,
    but never so far that the way over it leaves less than
    ``ROAD_CULVERT_COVER_M`` over the pipe within ``_COVER_REACH_M`` (or its
    carriageway's half width) of the way's centre line: there the cover
    wins, the pipe lies deeper and its mouth is more than half drowned
    (``cover_won`` on the piece)."""
    half_len = ROAD_CULVERT_LENGTH_M / 2.0
    cover = ROAD_CULVERT_DIAMETER_M + ROAD_CULVERT_COVER_M
    centres = ends[0] + half_len * (2 * np.arange(n) + 1)
    a, mid, b, d = _pieces(point_at, centres, half_len)
    road_top = _road_over_pieces(heights, a, b, crossing)
    over_xz = np.stack([a, mid, b], axis=1).reshape(-1, 2)
    over = heights.at(over_xz[:, 0], over_xz[:, 1])
    if not np.isfinite(over).all():
        over = np.where(np.isfinite(over), over, np.nanmin(over) if np.isfinite(over).any() else 0.0)
    over = over.reshape(n, 3)
    at_end = np.where(is_open, mouth[:, 0] - ROAD_CULVERT_SINK_M, mouth[:, 0] - cover)
    out = []
    for i in range(n):
        t = (centres[i] - ends[0]) / (ends[1] - ends[0])
        bottom = float(at_end[0] + t * (at_end[1] - at_end[0]))
        bottom = min(bottom, float(over[i].min()) - cover)
        for k, last in ((0, i == 0), (1, i == n - 1)):
            if last and is_open[k]:
                bottom = max(bottom, float(mouth[k, 0]) - ROAD_CULVERT_DIAMETER_M / 2.0)
        piece = {
            "cx": float(mid[i, 0]), "cz": float(mid[i, 1]), "y": bottom,
            "yaw": culvert_yaw_deg(float(d[i, 0]), float(d[i, 1])),
        }
        if np.isfinite(road_top[i]) and bottom > road_top[i] - cover + 1e-9:
            piece["y"] = float(road_top[i] - cover)
            piece["cover_won"] = True
        out.append(piece)
    return out


# #648: the way's cover is held over a small pipe this far from its centre
# line at least (its carriageway's half width where that is wider).
_COVER_REACH_M = 2.0


def _road_over_pieces(heights, a, b, crossing) -> np.ndarray:
    """Per piece (ends ``a`` to ``b``), the lowest ground over it within the
    way's reach of its centre line (``_COVER_REACH_M``, or the carriageway's
    half width); inf where none of it lies there or without a way."""
    from config.roads import ROAD_BED_MARGIN_M

    n = len(a)
    top = np.full(n, np.inf)
    if not crossing or crossing.get("road_dir") is None or crossing.get("x") is None:
        return top
    rx, rz = (float(v) for v in crossing["road_dir"])
    norm = math.hypot(rx, rz)
    if norm <= 0:
        return top
    rx, rz = rx / norm, rz / norm
    reach = max(_COVER_REACH_M, float(crossing.get("road_half_m") or 0.0) - ROAD_BED_MARGIN_M)
    t = np.linspace(0.0, 1.0, 17)
    for i in range(n):
        xs = a[i, 0] + (b[i, 0] - a[i, 0]) * t
        zs = a[i, 1] + (b[i, 1] - a[i, 1]) * t
        across = np.abs((xs - crossing["x"]) * rz - (zs - crossing["z"]) * rx)
        under = across <= reach
        if not under.any():
            continue
        h = np.asarray(heights.at(xs[under], zs[under]), dtype=np.float64)
        h = h[np.isfinite(h)]
        if h.size:
            top[i] = float(h.min())
    return top


def _road_edge_m(crossing: dict) -> float:
    """How far the level carriageway at ``crossing`` reaches along the stream
    from its middle."""
    from config.roads import ROAD_BED_MARGIN_M

    sin = max(math.sin(math.radians(crossing.get("angle_deg") or 90.0)), 1e-3)
    return max(0.0, float(crossing["road_half_m"]) - ROAD_BED_MARGIN_M) / sin


def _large_chain(crossing, heights, point_at, ends, bed, is_open) -> list[dict] | None:
    """The chain of ``ROAD_CULVERT_LARGE_PREFAB`` from one end to the other
    (``_large_ends``), the pieces overlapping at least as their sockets do;
    ``None`` where the road over it leaves no room (#634, D6). ``bed``: the
    bed in front of each end (the ground over a buried one). A chain joined
    under several roads (``_join_large_chains``) is covered by them all."""
    half_len = ROAD_CULVERT_LARGE_LENGTH_M / 2.0
    span = float(ends[1] - ends[0])
    n = max(1, math.ceil((span - ROAD_CULVERT_LARGE_LENGTH_M) / ROAD_CULVERT_LARGE_PITCH_M - 1e-9) + 1)
    # Joined as the probe measured them, from each mouth inwards; the one
    # joint left over, under the road, overlaps a little more.
    west = (n + 1) // 2
    centres = np.concatenate([
        ends[0] + half_len + ROAD_CULVERT_LARGE_PITCH_M * np.arange(west),
        (ends[1] - half_len - ROAD_CULVERT_LARGE_PITCH_M * np.arange(n - west))[::-1],
    ])
    if n == 1:
        centres = np.array([(ends[0] + ends[1]) / 2.0])
    # The road's surface over the chain: its carriageway, where the bed is
    # level, at the crossing and either edge.
    edge = _road_edge_m(crossing)
    roads = (crossing.get("large_mouths") or {}).get("roads_m") or [(-edge, 0.0, edge)]
    road_xz = point_at(np.array(roads, dtype=np.float64).ravel())
    road = heights.at(road_xz[:, 0], road_xz[:, 1])
    if not np.isfinite(road).any():
        return None
    cap = float(np.nanmin(road)) - ROAD_CULVERT_LARGE_DIAMETER_M - ROAD_CULVERT_LARGE_COVER_M
    buried = ROAD_CULVERT_LARGE_DIAMETER_M + ROAD_CULVERT_LARGE_COVER_M
    at_end = np.where(is_open, bed - ROAD_CULVERT_LARGE_SINK_M, bed - buried)
    lowest = np.where(is_open, bed - ROAD_CULVERT_LARGE_MAX_SINK_M, -np.inf)
    a, mid, b, d = _pieces(point_at, centres, half_len)
    out = []
    for i in range(n):
        t = (centres[i] - ends[0]) / span if span > 0 else 0.5
        bottom = min(float(at_end[0] + t * (at_end[1] - at_end[0])), cap)
        for k, last in ((0, i == 0), (1, i == n - 1)):
            if last and bottom < lowest[k] - 1e-6:
                return None
        out.append({
            "cx": float(mid[i, 0]), "cz": float(mid[i, 1]), "y": bottom,
            "yaw": culvert_yaw_deg(float(d[i, 0]), float(d[i, 1])), "size": "large",
        })
    return out


def narrow_large_mouths(elevation, crossings, profiles, terrain_size_m, keep=None) -> dict:
    """#664: narrow the stream's bed in front of every open mouth of a chain
    of ``ROAD_CULVERT_LARGE_PREFAB``, and fix where those chains end.

    ``elevation``: the heightmap (row 0 north) after the channels were carved
    and the road bed laid, changed in place. ``crossings``: the
    ``find_stream_crossings`` records; each that may get the large pipe is
    given ``large_mouths`` (``ends_m``: back and ahead, ``bed_y``, ``open``),
    as ``_large_ends`` reads them on this ground before any of it is
    narrowed: the pipes and the water (``place_stream_culverts``,
    ``stream_water_ends``) then end at the mouth the bed was narrowed to,
    the pipes as deep in the bed as it was read here (``shift_large_mouths``
    when the ground's datum moves). Chains that meet are joined first
    (``_join_large_chains``, #725). ``profiles``: the carve's lines (``px``,
    ``surface_level``), for the water's level. ``keep``: cells never raised
    (lakes, the sea, river areas).

    The bed is ``large_mouth_width_m`` wide: the rule's
    ``STREAM_CULVERT_LARGE_MOUTH_WIDTH_M`` at the mouth and inside it and
    ``RIVER_WIDTH_RAMP_SHARE`` wider for every metre away from it, and no
    narrower than the mesh holds water in. The ground is only raised, never
    lowered.

    #667: one cross-section for every direction over the grid. At the rule's
    width the ground lies at the water's level; from there it rises
    ``STREAM_CULVERT_LARGE_SIDE_SLOPE`` a metre outwards, up to the bank
    (``STREAM_CULVERT_LARGE_BANK_M`` over the water at the mouth,
    ``STREAM_CULVERT_LARGE_BANK_END_M`` from
    ``STREAM_CULVERT_LARGE_BANK_TAPER_M`` out), and falls as much a metre
    inwards, down to the bed as it was carved. Every vertex is set on that
    section by its own distance from the bed's middle, the carve's own row
    of cells too, so the waterline follows the rule's width and not the
    staircase of the cells. The middle is the stream's own line, which the
    pipes lie on and the water is written along, not the row of vertices
    the carve cut nearest to it. Left as they are: ``keep``, the centre
    cells of any other carved line, and ground lying deeper under the water
    than a bed does. Returns counts."""
    from config.rivers import (
        RIVER_SURFACE_BELOW_LEVEL_M,
        RIVER_WIDTH_RAMP_SHARE,
        STREAM_DEPTH_M,
        STREAM_MAX_HALF_WIDTH_M,
    )
    import shapely
    from scipy.spatial import cKDTree
    from services.forest_planter import TerrainHeights

    stats = {"chains": 0, "joined": 0, "mouths": 0, "raised_cells": 0, "max_raise_m": 0.0, "no_own_line": 0}
    large = [
        c for c in (crossings or [])
        if _large_pipe_fits(c) and c.get("water_dir") is not None
        and c.get("angle_deg") is not None and c.get("x") is not None
    ]
    if not large or elevation is None or not terrain_size_m:
        return stats
    rows, cols = elevation.shape
    cell_x = float(terrain_size_m[0]) / (cols - 1)
    cell_z = float(terrain_size_m[1]) / (rows - 1)
    cell = 0.5 * (cell_x + cell_z)

    # 1. The water's level along the streams, and each line's own cells.
    xs, zs, levels, owner = [], [], [], []
    own_line: dict[int, object] = {}
    centre = np.zeros((rows, cols), dtype=np.int32)
    for number, prof in enumerate(profiles or (), start=1):
        px = np.asarray(prof.get("px"), dtype=np.float64)
        if px.ndim != 2 or len(px) < 2:
            continue
        centre[
            np.rint(np.clip(px[:, 1], 0.0, rows - 1.0)).astype(np.intp),
            np.rint(np.clip(px[:, 0], 0.0, cols - 1.0)).astype(np.intp),
        ] = number
        surface = prof.get("surface_level")
        if prof.get("water_type") != "stream" or surface is None or len(surface) != len(px):
            continue
        xs.append(px[:, 0] * cell_x)
        zs.append((rows - 1 - px[:, 1]) * cell_z)
        levels.append(np.asarray(surface, dtype=np.float64) - RIVER_SURFACE_BELOW_LEVEL_M)
        owner.append(np.full(len(px), number, dtype=np.int32))
        own_line[number] = np.column_stack((xs[-1], zs[-1]))
    water = levels_all = None
    if xs:
        water = cKDTree(np.column_stack((np.concatenate(xs), np.concatenate(zs))))
        levels_all = np.concatenate(levels)
        owner = np.concatenate(owner)

    def level_at(xz):
        return levels_all[water.query(np.asarray(xz, dtype=np.float64))[1]]

    # 2. Every chain's ends, on the ground as it is.
    heights = TerrainHeights(np.array(elevation, dtype=np.float64), cell_x)
    mouths, chains = [], []
    for c in large:
        point_at, dir_at = chain_path(c)
        ends, bed, is_open = _large_ends(
            c, heights, point_at, dir_at, level_at if water is not None else None)
        c["large_mouths"] = {
            "ends_m": (float(-ends[0]), float(ends[1])),
            "bed_y": (float(bed[0]), float(bed[1])),
            "open": (bool(is_open[0]), bool(is_open[1])),
        }
        if _large_chain(c, heights, point_at, ends, bed, is_open) is not None:
            chains.append({"crossing": c, "point_at": point_at, "dir_at": dir_at,
                           "ends": ends, "bed": bed, "open": is_open})
    # #725: chains that meet are one, with a mouth at its two ends only.
    stats["joined"] = _join_large_chains(chains, heights)
    for chain in chains:
        recorded = chain["crossing"]["large_mouths"]
        if recorded.get("shared"):
            continue
        stats["chains"] += 1
        back, ahead = recorded["ends_m"]
        mouths.extend(
            (chain["point_at"], end, sign)
            for end, sign, is_open in zip((-back, ahead), (-1.0, 1.0), recorded["open"]) if is_open
        )
    if not mouths or water is None:
        return stats
    levels = levels_all
    kept = np.zeros((rows, cols), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)

    # 3. The ground beside each mouth.
    width = STREAM_CULVERT_LARGE_MOUTH_WIDTH_M
    slope = STREAM_CULVERT_LARGE_SIDE_SLOPE
    depth = STREAM_DEPTH_M - RIVER_SURFACE_BELOW_LEVEL_M
    out_m = max(0.0, 2.0 * STREAM_MAX_HALF_WIDTH_M - width) / RIVER_WIDTH_RAMP_SHARE
    in_m = STREAM_CULVERT_LARGE_WATER_IN_M + _MOUTH_IN_M
    side = STREAM_MAX_HALF_WIDTH_M + cell
    s_out = np.arange(-in_m - 0.25, out_m + 0.25 + 1e-9, 0.25)
    for point_at, end, sign in mouths:
        line = point_at(end + sign * s_out)
        # The stream's own lines: those that run through this mouth.
        mouth_xz = point_at(end + sign * np.array([0.0, 1.0, 2.0]))
        own = np.unique(owner[np.concatenate(water.query_ball_point(mouth_xz, _OWN_LINE_M)).astype(np.intp)])
        if len(own):
            # The bed's middle is the stream's line as the carve and the
            # water have it. The chain's path is that line too, but runs
            # straight on where the crossing's record of it ends.
            stream = shapely.multilinestrings([shapely.linestrings(own_line[k]) for k in own])
            to = shapely.get_coordinates(shapely.shortest_line(shapely.points(line), stream))[1::2] - line
            to[np.hypot(to[:, 0], to[:, 1]) > _MOUTH_BED_SEARCH_M] = 0.0
            line = line + to
        else:
            stats["no_own_line"] += 1
        c0 = max(0, int(math.floor((line[:, 0].min() - side) / cell_x)))
        c1 = min(cols - 1, int(math.ceil((line[:, 0].max() + side) / cell_x)))
        r0 = max(0, int(math.floor((rows - 1) - (line[:, 1].max() + side) / cell_z)))
        r1 = min(rows - 1, int(math.ceil((rows - 1) - (line[:, 1].min() - side) / cell_z)))
        if c0 > c1 or r0 > r1:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        vertices = np.column_stack((cc.ravel() * cell_x, ((rows - 1) - rr.ravel()) * cell_z))
        d, i = cKDTree(line).query(vertices)
        far, near = water.query(vertices)
        s = s_out[i]
        half = large_mouth_width_m(s, cell) / 2.0
        bank = np.interp(
            s, [0.0, STREAM_CULVERT_LARGE_BANK_TAPER_M],
            [STREAM_CULVERT_LARGE_BANK_M, STREAM_CULVERT_LARGE_BANK_END_M],
        )
        # One section through the water's edge at the rule's width: up to
        # the bank outside it, down to the bed inside it.
        target = levels[near] + np.minimum(slope * (d - half), bank)
        window = elevation[r0:r1 + 1, c0:c1 + 1]
        ground = window.ravel()
        others = centre[r0:r1 + 1, c0:c1 + 1].ravel()
        others = (others != 0) & ~np.isin(others, own)
        raise_ = (
            (i > 0) & (i < len(s_out) - 1) & (d <= side)
            & (far <= side + cell) & ~kept[r0:r1 + 1, c0:c1 + 1].ravel() & ~others
            & (target > ground)
            # Ground lying deeper under the water than the bed does is not
            # the stream's (a hillside falling away, another cut): left.
            & (levels[near] - ground <= depth + _MOUTH_BED_SLACK_M)
        )
        if not raise_.any():
            continue
        stats["max_raise_m"] = max(stats["max_raise_m"], float((target - ground)[raise_].max()))
        stats["raised_cells"] += int(raise_.sum())
        window[...] = np.where(raise_, target, ground).reshape(window.shape)
        stats["mouths"] += 1
    stats["max_raise_m"] = round(stats["max_raise_m"], 2)
    return stats
