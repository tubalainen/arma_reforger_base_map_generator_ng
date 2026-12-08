"""
Culverts under the ditch entrances (#334).

A field or forest entrance fills the ditch beside a rural road (#332). In
reality a pipe runs under the fill, so the ditch drains through it. This
module decides where those pipes go, on the finished ground:

* one ``ROAD_CULVERT_PREFAB`` at each end of an entrance, lying along the
  ditch on its bottom, its mouth ``ROAD_CULVERT_MOUTH_OUT_M`` past the toe of
  the fill and its other end under the fill, sunk into the ditch bottom far
  enough for the fill to cover that end (at most half the mouth);
* only where the ditch is really there beyond the entrance at both ends: the
  ground at the mouth and a little further on lies at least
  ``ROAD_CULVERT_MIN_DITCH_M`` below the road. Water, a building, town, a
  steep slope, another road's bed or the end of the road can each leave an
  entrance with no ditch to drain, and then it gets no pipe.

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
    ROAD_CULVERT_MIN_DITCH_M,
    ROAD_CULVERT_MOUTH_OUT_M,
    ROAD_CULVERT_SINK_M,
    ROAD_DITCH_CROSSING_RAMP_M,
    ROAD_DITCH_CROSSING_WIDTH_M,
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
    """The pipes for ``entrances`` (``road_bed._entrances`` records) on the
    ground ``heights`` (``TerrainHeights``).

    Returns ``(pipes, counts)``. Each pipe is ``{"x", "y", "z", "yaw"}``: the
    prefab's origin in local terrain metres (``y`` absolute) and its yaw in
    degrees. ``counts`` says how many entrances got pipes and why the others
    did not.
    """
    toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
    mouth_at = toe + ROAD_CULVERT_MOUTH_OUT_M
    half = ROAD_CULVERT_LENGTH_M / 2.0
    pipes: list[dict] = []
    counts = {"entrances": 0, "with_pipes": 0, "no_ditch": 0, "off_terrain": 0}
    for entrance in entrances or []:
        # Roads run on past the terrain: an entrance off the map is not one.
        if not np.isfinite(heights.at(np.array([entrance["x"]]), np.array([entrance["z"]]))).all():
            continue
        counts["entrances"] += 1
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
            ends.append((mouth, beyond, inner, centre))
        xs = [entrance["x"]] + [p[0] for end in ends for p in end[:3]]
        zs = [entrance["z"]] + [p[1] for end in ends for p in end[:3]]
        ys = heights.at(np.array(xs), np.array(zs))
        if not np.isfinite(ys).all():
            counts["off_terrain"] += 1
            continue
        road = float(ys[0])
        # Per end: the ground at the mouth, beyond it, and over the far end.
        grounds = ys[1:].reshape(2, 3)
        if (grounds[:, :2] > road - ROAD_CULVERT_MIN_DITCH_M).any():
            counts["no_ditch"] += 1
            continue
        yaw = culvert_yaw_deg(ax, az)
        # The origin, from the centre of the pipe's length.
        off_e, off_n = local_to_world(ROAD_CULVERT_CENTRE_X_M, 0.0, yaw)
        for (_, _, _, centre), (at_mouth, _, over_end) in zip(ends, grounds):
            bottom = min(
                float(at_mouth) - ROAD_CULVERT_SINK_M,
                float(over_end) - ROAD_CULVERT_DIAMETER_M - ROAD_CULVERT_COVER_M,
            )
            bottom = max(bottom, float(at_mouth) - ROAD_CULVERT_DIAMETER_M / 2.0)
            pipes.append({
                "x": centre[0] - off_e,
                "y": bottom,
                "z": centre[1] - off_n,
                "yaw": yaw,
            })
        counts["with_pipes"] += 1
    return pipes, counts


# Stream crossings (#336). A mouth stands no further from the road than this:
# a stretch OSM puts under ground for longer (a stream piped under a town)
# comes out far from the road, and gets no pipe on that side.
STREAM_CULVERT_MAX_REACH_M = 20.0
# A mouth is open where the ground there lies this far below the mean of the
# ground either side of the stream (a channel); elsewhere it gets no pipe.
STREAM_CULVERT_CHANNEL_M = 0.2
# Where the banks are read: past the carved channel and its banks (#304:
# FLOW_BANK_PX on the 2 m grid).
_BANK_M = 6.0
# A pipe whose centre lies this close to one already laid, along the same
# line, is the same pipe: two crossings of one stream close together.
_SAME_PIPE_M = 3.0


def place_stream_culverts(crossings, heights) -> tuple[list[dict], dict]:
    """The pipes under the roads at ``crossings``
    (``stream_crossings.find_stream_crossings`` records) on the ground
    ``heights`` (``TerrainHeights``), after the road bed was laid over them.

    As under the ditch entrances (#334), one ``ROAD_CULVERT_PREFAB`` at each
    mouth, lying along the stream, its outer end where the water comes out:
    ``ROAD_CULVERT_MOUTH_OUT_M`` past the toe of the embankment (the bed and
    its shoulder, wider where the road crosses at a slant), or the end of a
    stretch OSM puts under ground (``covered_m``), whichever is further. The
    pipes between would lie wholly under the road, where no one sees them,
    and each is a replicated, destructible prop, so they are not laid.

    A mouth gets its pipe only where it lies in the stream's channel, within
    ``STREAM_CULVERT_MAX_REACH_M`` of the road: a stretch under ground that
    runs on further, or a stream not carved there, has nothing to see. The
    pipe's bottom is ``ROAD_CULVERT_SINK_M`` into the bed at the mouth, lower
    where the ground over it would not cover it by ``ROAD_CULVERT_COVER_M``,
    and never more than half the mouth below the bed. Where two crossings of
    one stream lie close together a pipe already laid is not laid twice.

    Returns ``(pipes, counts)``, the pipes as ``place_culverts`` gives them.
    """
    from config.roads import ROAD_BED_SHOULDER_M

    half_len = ROAD_CULVERT_LENGTH_M / 2.0
    cover = ROAD_CULVERT_DIAMETER_M + ROAD_CULVERT_COVER_M
    pipes: list[dict] = []
    laid: list[tuple[float, float, float]] = []
    counts = {
        "crossings": 0, "with_pipes": 0, "stream_pipes": 0, "covered": 0,
        "open_mouths": 0, "no_channel": 0, "too_far": 0, "shared_pipes": 0,
    }
    for crossing in crossings or []:
        counts["crossings"] += 1
        counts["covered"] += bool(crossing.get("covered"))
        wx, wz = crossing["water_dir"]
        x0, z0 = crossing["x"], crossing["z"]
        nx, nz = -wz, wx
        sin = max(math.sin(math.radians(crossing["angle_deg"])), 1e-3)
        reach = (crossing["road_half_m"] + ROAD_BED_SHOULDER_M) / sin + ROAD_CULVERT_MOUTH_OUT_M
        yaw = culvert_yaw_deg(wx, wz)
        off_e, off_n = local_to_world(ROAD_CULVERT_CENTRE_X_M, 0.0, yaw)
        got = False
        for k, covered in zip((-1.0, 1.0), crossing.get("covered_m") or (0.0, 0.0)):
            out = max(reach, float(covered))
            if out > STREAM_CULVERT_MAX_REACH_M:
                counts["too_far"] += 1
                continue
            # The mouth and the banks beside it, then the pipe's inner end
            # and its centre.
            along = k * np.array([out, out, out, out - 2 * half_len, out - half_len])
            side = np.array([0.0, -_BANK_M, _BANK_M, 0.0, 0.0])
            ys = heights.at(x0 + wx * along + nx * side, z0 + wz * along + nz * side)
            if not np.isfinite(ys).all():
                counts["no_channel"] += 1
                continue
            mouth = float(ys[0])
            # Against the mean of the banks: on a hillside the bank below the
            # stream may lie lower than its bed.
            if mouth > float(ys[1:3].mean()) - STREAM_CULVERT_CHANNEL_M:
                counts["no_channel"] += 1
                continue
            counts["open_mouths"] += 1
            bottom = min(mouth - ROAD_CULVERT_SINK_M, float(ys[3:].min()) - cover)
            bottom = max(bottom, mouth - ROAD_CULVERT_DIAMETER_M / 2.0)
            centre = k * (out - half_len)
            cx, cz = x0 + wx * centre, z0 + wz * centre
            if any(
                math.hypot(lx - cx, lz - cz) < _SAME_PIPE_M
                and min(abs(ly - yaw) % 180.0, 180.0 - abs(ly - yaw) % 180.0) < 15.0
                for lx, lz, ly in laid
            ):
                counts["shared_pipes"] += 1
                got = True
                continue
            laid.append((cx, cz, yaw))
            pipes.append({"x": cx - off_e, "y": bottom, "z": cz - off_n, "yaw": yaw})
            got = True
        counts["with_pipes"] += got
    counts["stream_pipes"] = len(pipes)
    return pipes, counts
