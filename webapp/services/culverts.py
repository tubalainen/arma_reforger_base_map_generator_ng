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


# Stream crossings (#336): the most pipes laid under one road. A road
# crossing a stream at CROSSING_MIN_ANGLE_DEG on a wide embankment needs a
# long run; past this the pipe is cut at the run's length either side.
STREAM_CULVERT_MAX_PIPES = 10


def place_stream_culverts(crossings, heights) -> tuple[list[dict], dict]:
    """The pipes under the roads at ``crossings``
    (``stream_crossings.find_stream_crossings`` records) on the ground
    ``heights`` (``TerrainHeights``), after the road bed was laid over them.

    Each crossing gets a run of ``ROAD_CULVERT_PREFAB`` end to end along the
    stream, centred on the road, long enough to pass under the bed and its
    shoulders and stand ``ROAD_CULVERT_MOUTH_OUT_M`` out past the toe at each
    end. Every pipe lies level; its bottom follows a straight line from the
    stream bed at one mouth to the bed at the other (``ROAD_CULVERT_SINK_M``
    into it), and lower where the ground over it would not cover it by
    ``ROAD_CULVERT_COVER_M``. The two mouth pipes keep at least half their
    mouth open.

    Every crossing gets its pipes: the road bed was laid over each one, and
    an embankment with no pipe under it would be a dam. Returns
    ``(pipes, counts)``, the pipes as ``place_culverts`` gives them.
    """
    from config.roads import ROAD_BED_SHOULDER_M

    half_len = ROAD_CULVERT_LENGTH_M / 2.0
    pipes: list[dict] = []
    counts = {"crossings": 0, "stream_pipes": 0, "covered": 0}
    for crossing in crossings or []:
        counts["crossings"] += 1
        counts["covered"] += bool(crossing.get("covered"))
        wx, wz = crossing["water_dir"]
        sin = max(math.sin(math.radians(crossing["angle_deg"])), 1e-3)
        # The embankment's width along the stream, toe to toe.
        span = 2.0 * (crossing["road_half_m"] + ROAD_BED_SHOULDER_M) / sin
        n = math.ceil((span + 2.0 * ROAD_CULVERT_MOUTH_OUT_M) / ROAD_CULVERT_LENGTH_M)
        n = max(1, min(STREAM_CULVERT_MAX_PIPES, n))
        reach = n * half_len
        x0, z0 = crossing["x"], crossing["z"]
        # Each pipe's centre, along the stream from one mouth to the other.
        offsets = [-reach + half_len * (2 * i + 1) for i in range(n)]
        mouths = np.array([-reach, reach])
        # Ground at the two mouths, and at each pipe's two ends and centre.
        along = np.concatenate([
            mouths,
            np.array([[o - half_len, o, o + half_len] for o in offsets]).ravel(),
        ])
        ys = heights.at(x0 + wx * along, z0 + wz * along)
        if not np.isfinite(ys).all():
            # Clamp to what the terrain has; a crossing is kept inside it.
            ys = np.where(np.isfinite(ys), ys, np.nanmin(ys) if np.isfinite(ys).any() else 0.0)
        mouth_ground = ys[:2]
        over = ys[2:].reshape(n, 3)
        bottoms_at_mouth = mouth_ground - ROAD_CULVERT_SINK_M
        yaw = culvert_yaw_deg(wx, wz)
        off_e, off_n = local_to_world(ROAD_CULVERT_CENTRE_X_M, 0.0, yaw)
        for i, offset in enumerate(offsets):
            t = (offset + reach) / (2.0 * reach)
            bottom = float(bottoms_at_mouth[0] + t * (bottoms_at_mouth[1] - bottoms_at_mouth[0]))
            bottom = min(bottom, float(over[i].min()) - ROAD_CULVERT_DIAMETER_M - ROAD_CULVERT_COVER_M)
            if i == 0:
                bottom = max(bottom, float(mouth_ground[0]) - ROAD_CULVERT_DIAMETER_M / 2.0)
            if i == n - 1:
                bottom = max(bottom, float(mouth_ground[1]) - ROAD_CULVERT_DIAMETER_M / 2.0)
            pipes.append({
                "x": x0 + wx * offset - off_e,
                "y": bottom,
                "z": z0 + wz * offset - off_n,
                "yaw": yaw,
            })
            counts["stream_pipes"] += 1
    return pipes, counts
