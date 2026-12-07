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
