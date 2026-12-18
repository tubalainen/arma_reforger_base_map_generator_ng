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
    from config.roads import ROAD_BED_SHOULDER_M

    sin = max(math.sin(math.radians(crossing["angle_deg"])), 1e-3)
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
    # Spread the slack over both ends.
    slack = (n * ROAD_CULVERT_LENGTH_M - back - ahead) / 2.0
    return back + slack, ahead + slack, n, too_far


def place_stream_culverts(crossings, heights) -> tuple[list[dict], dict]:
    """The pipes under the roads at ``crossings``
    (``stream_crossings.find_stream_crossings`` records) on the ground
    ``heights`` (``TerrainHeights``), after the road bed was laid over them.

    Every crossing gets a chain of ``ROAD_CULVERT_PREFAB`` end to end along
    the stream (the owner's choice on #336): on each side as far as
    ``ROAD_CULVERT_MOUTH_OUT_M`` past the toe of the embankment (the bed and
    its shoulder, further where the road crosses at a slant), or the end of
    a stretch OSM puts under ground (``covered_m``), whichever is further,
    and ``STREAM_CULVERT_MAX_REACH_M`` at most. Every pipe lies level.

    An end is open where it lies in the stream's channel: the bottom there is
    ``ROAD_CULVERT_SINK_M`` into the bed, never more than half the mouth
    below it. An end on level ground (a stretch under ground running on, a
    stream not carved there) is buried. In between, the bottoms run straight
    from one end to the other, and lower where the ground over a pipe would
    not cover it by ``ROAD_CULVERT_COVER_M``.

    The road bed was laid over each crossing, and an embankment with no pipe
    in it would be a dam, so none is left without. Where two crossings of one
    stream lie close together their chains overlap; a pipe already laid is
    not laid twice. Returns ``(pipes, counts)``, the pipes as
    ``place_culverts`` gives them.
    """
    half_len = ROAD_CULVERT_LENGTH_M / 2.0
    cover = ROAD_CULVERT_DIAMETER_M + ROAD_CULVERT_COVER_M
    pipes: list[dict] = []
    laid: list[tuple[float, float, float]] = []
    counts = {
        "crossings": 0, "crossings_with_pipes": 0, "stream_pipes": 0, "covered": 0,
        "open_mouths": 0, "buried_ends": 0, "too_far": 0, "shared_pipes": 0,
    }
    for crossing in crossings or []:
        counts["crossings"] += 1
        counts["covered"] += bool(crossing.get("covered"))
        wx, wz = crossing["water_dir"]
        x0, z0 = crossing["x"], crossing["z"]
        nx, nz = -wz, wx
        back, ahead, n, too_far = stream_chain_ends(crossing)
        counts["too_far"] += too_far
        ends = np.array([-back, ahead])
        offsets = [ends[0] + half_len * (2 * i + 1) for i in range(n)]
        # Ground at the two ends and either side of each (the banks), and at
        # each pipe's two ends and centre.
        along = np.concatenate([
            np.repeat(ends, 3),
            np.array([[o - half_len, o, o + half_len] for o in offsets]).ravel(),
        ])
        side = np.concatenate([np.tile([0.0, -_BANK_M, _BANK_M], 2), np.zeros(3 * n)])
        ys = heights.at(x0 + wx * along + nx * side, z0 + wz * along + nz * side)
        if not np.isfinite(ys).all():
            # Clamp to what the terrain has; a crossing is kept inside it.
            ys = np.where(np.isfinite(ys), ys, np.nanmin(ys) if np.isfinite(ys).any() else 0.0)
        mouth = ys[:6].reshape(2, 3)
        over = ys[6:].reshape(n, 3)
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
        counts["open_mouths"] += int(is_open.sum())
        counts["buried_ends"] += int((~is_open).sum())
        at_end = np.where(is_open, mouth[:, 0] - ROAD_CULVERT_SINK_M, mouth[:, 0] - cover)
        yaw = culvert_yaw_deg(wx, wz)
        off_e, off_n = local_to_world(ROAD_CULVERT_CENTRE_X_M, 0.0, yaw)
        mine: list[tuple[float, float, float]] = []
        for i, offset in enumerate(offsets):
            t = (offset - ends[0]) / (ends[1] - ends[0])
            bottom = float(at_end[0] + t * (at_end[1] - at_end[0]))
            bottom = min(bottom, float(over[i].min()) - cover)
            for k, last in ((0, i == 0), (1, i == n - 1)):
                if last and is_open[k]:
                    bottom = max(bottom, float(mouth[k, 0]) - ROAD_CULVERT_DIAMETER_M / 2.0)
            cx, cz = x0 + wx * offset, z0 + wz * offset
            if any(
                math.hypot(lx - cx, lz - cz) < _SAME_PIPE_M
                and min(abs(ly - yaw) % 180.0, 180.0 - abs(ly - yaw) % 180.0) < 15.0
                for lx, lz, ly in laid
            ):
                counts["shared_pipes"] += 1
                continue
            mine.append((cx, cz, yaw))
            pipes.append({"x": cx - off_e, "y": bottom, "z": cz - off_n, "yaw": yaw})
        laid.extend(mine)
        counts["crossings_with_pipes"] += 1
    counts["stream_pipes"] = len(pipes)
    return pipes, counts
