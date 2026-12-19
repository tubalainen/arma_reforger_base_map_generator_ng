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


def stream_water_ends(crossing: dict, heights=None) -> tuple[float, float]:
    """Where the stream's water ends at ``crossing``, against and along
    ``water_dir`` from it (both positive): at the chain's ends
    (``stream_chain_ends``), and ``STREAM_CULVERT_LARGE_WATER_IN_M`` into
    each open mouth of a chain of ``ROAD_CULVERT_LARGE_PREFAB`` (#634): its
    straight end then lies in the 1.59 m bore, under the crown, instead of
    in front of a dry mouth. ``heights``: the finished ground
    (``TerrainHeights``); without it, at the chain's ends."""
    back, ahead, n, _far = stream_chain_ends(crossing)
    if heights is None or not _large_pipe_fits(crossing):
        return back, ahead
    point_at, dir_at = chain_path(crossing)
    ends = np.array([-back, ahead])
    mouth, is_open = _mouths(crossing, heights, point_at, dir_at, ends)
    if _large_chain(crossing, heights, point_at, ends, mouth, is_open) is None:
        return back, ahead
    into = STREAM_CULVERT_LARGE_WATER_IN_M
    return (back - into if is_open[0] else back), (ahead - into if is_open[1] else ahead)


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
    over it would not cover it by ``ROAD_CULVERT_COVER_M``.

    The road bed was laid over each crossing, and an embankment with no pipe
    in it would be a dam, so none is left without. Where two crossings of one
    stream lie close together their chains overlap; a pipe already laid is
    not laid twice. Returns ``(pipes, counts)``, the pipes as
    ``place_culverts`` gives them, a large one with ``"size": "large"``.
    """
    pipes: list[dict] = []
    laid: list[tuple[float, float, float, float]] = []
    counts = {
        "crossings": 0, "crossings_with_pipes": 0, "stream_pipes": 0, "covered": 0,
        "open_mouths": 0, "buried_ends": 0, "too_far": 0, "shared_pipes": 0,
        "large_chains": 0, "large_pipes": 0, "large_no_room": 0,
    }
    # The large chains first: a small one on the same stream (a track beside
    # the road) is then not laid inside the large pipe's bore.
    for crossing in sorted(crossings or [], key=lambda c: not _large_pipe_fits(c)):
        counts["crossings"] += 1
        counts["covered"] += bool(crossing.get("covered"))
        x0, z0 = crossing["x"], crossing["z"]
        back, ahead, n, too_far = stream_chain_ends(crossing)
        counts["too_far"] += too_far
        point_at, dir_at = chain_path(crossing)
        ends = np.array([-back, ahead])
        mouth, is_open = _mouths(crossing, heights, point_at, dir_at, ends)
        counts["open_mouths"] += int(is_open.sum())
        counts["buried_ends"] += int((~is_open).sum())

        chain = None
        if _large_pipe_fits(crossing):
            chain = _large_chain(crossing, heights, point_at, ends, mouth, is_open)
            if chain is None:
                counts["large_no_room"] += 1
            else:
                counts["large_chains"] += 1
        if chain is None:
            chain = _small_chain(heights, point_at, ends, n, mouth, is_open)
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


def _small_chain(heights, point_at, ends, n, mouth, is_open) -> list[dict]:
    half_len = ROAD_CULVERT_LENGTH_M / 2.0
    cover = ROAD_CULVERT_DIAMETER_M + ROAD_CULVERT_COVER_M
    centres = ends[0] + half_len * (2 * np.arange(n) + 1)
    a, mid, b, d = _pieces(point_at, centres, half_len)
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
        out.append({
            "cx": float(mid[i, 0]), "cz": float(mid[i, 1]), "y": bottom,
            "yaw": culvert_yaw_deg(float(d[i, 0]), float(d[i, 1])),
        })
    return out


def _large_chain(crossing, heights, point_at, ends, mouth, is_open) -> list[dict] | None:
    """The chain of ``ROAD_CULVERT_LARGE_PREFAB`` from one end to the other,
    the pieces overlapping at least as their sockets do; ``None`` where the
    road over it leaves no room (#634, D6)."""
    from config.roads import ROAD_BED_MARGIN_M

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
    sin = max(math.sin(math.radians(crossing.get("angle_deg") or 90.0)), 1e-3)
    edge = max(0.0, float(crossing["road_half_m"]) - ROAD_BED_MARGIN_M) / sin
    road_xz = point_at(np.array([-edge, 0.0, edge]))
    road = heights.at(road_xz[:, 0], road_xz[:, 1])
    if not np.isfinite(road).any():
        return None
    cap = float(np.nanmin(road)) - ROAD_CULVERT_LARGE_DIAMETER_M - ROAD_CULVERT_LARGE_COVER_M
    buried = ROAD_CULVERT_LARGE_DIAMETER_M + ROAD_CULVERT_LARGE_COVER_M
    at_end = np.where(is_open, mouth[:, 0] - ROAD_CULVERT_LARGE_SINK_M, mouth[:, 0] - buried)
    lowest = np.where(is_open, mouth[:, 0] - ROAD_CULVERT_LARGE_MAX_SINK_M, -np.inf)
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
