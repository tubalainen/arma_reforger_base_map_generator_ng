"""A small stream's channel is narrower, at #628's depth (owner, 2026-12-20).

Before: the depth went by the distance to the nearest centre cell (the
line's cell at full depth and one each side at half, a bank of three cells):
7-8 m of water on the 2 m grid (median 7.96 m on the ground below). Now by
the true distance to the line, with a shorter bank: 6 m, the narrowest with
water over the whole line at every angle (a one-vertex floor left the ground
above the water on 15 % of a diagonal stream).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.colour_map import value_noise  # noqa: E402
from services.heightmap_generator import carve_flowing_water  # noqa: E402
from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M  # noqa: E402
from services.river_water import plan_river_water, stream_water_half_width_m  # noqa: E402
from services.utils.terrain_surface import sample_surface_local  # noqa: E402


def _streams(cell: float):
    """Streams at eight angles, each with a gentle meander, on rolling ground
    falling to the south: (ground, features, bbox, size)."""
    n = int(600 / cell) + 1
    size = ((n - 1) * cell, (n - 1) * cell)
    r, c = np.indices((n, n))
    xm, zm = c * cell, (n - 1 - r) * cell
    ground = 30 + 0.03 * zm + 0.01 * xm + 2.0 * value_noise(
        xm.ravel(), zm.ravel(), 60.0, 7).reshape(n, n)
    features = []
    for k, ang in enumerate([0, 17, 33, 45, 62, 80, 101, 128]):
        a = math.radians(ang)
        cx, cz = 80 + (k % 4) * 140, 150 + (k // 4) * 300
        dx, dz = math.sin(a) * 110, math.cos(a) * 110
        pts = [
            [cx + dx * s + 4 * math.sin(s * 5) * math.cos(a),
             cz + dz * s - 4 * math.sin(s * 5) * math.sin(a)]
            for s in np.linspace(1, -1, 40)
        ]
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": pts},
            "properties": {"water_type": "stream"},
        })
    return ground, {"type": "FeatureCollection", "features": features}, (0, 0, *size), size


def _measure(cell: float):
    ground, fc, bbox, size = _streams(cell)
    profiles: list = []
    carved, _ = carve_flowing_water(ground, fc, bbox, cell, profiles_out=profiles)
    stretches, _ = plan_river_water(profiles, carved, size)
    widths, depths = [], []
    for st in stretches:
        p = np.array(st.points)
        w = np.array(st.widths) if st.widths else np.full(len(p), st.width_m)
        along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2])))))
        inner = (along > 16.0) & (along < along[-1] - 16.0)     # past the tapered ends
        widths += list(w[inner])
        depths += list(p[inner, 1] - sample_surface_local(carved, p[inner, 0], p[inner, 2], size))
    return np.array(widths), np.array(depths), len(stretches)


class TestASmallStreamsChannelIsNarrower:
    def test_the_median_water_is_5_to_6_75_m_wide_and_0_6_to_0_8_m_deep(self):
        widths, depths, n = _measure(2.0)
        assert n >= 6 and len(widths) > 150
        assert 5.0 <= float(np.median(widths)) <= 6.75, np.median(widths)
        assert 0.6 <= float(np.median(depths)) <= 0.8, np.median(depths)

    def test_presence_the_old_channel_was_7_to_8_m_wide(self, monkeypatch):
        """Guard: with the old cut (nearest centre cell, three-cell bank) the
        same ground gives the old 7-8 m."""
        import config.rivers as rivers
        monkeypatch.setattr(rivers, "STREAM_CORE_FULL_PX", 1.0)
        monkeypatch.setattr(rivers, "STREAM_CORE_ZERO_PX", 2.0)
        monkeypatch.setattr(rivers, "STREAM_BANK_SHORTER_PX", 0)
        widths, _depths, _ = _measure(2.0)
        assert float(np.median(widths)) >= 7.0

    @pytest.mark.parametrize("angle", [0.0, 10.0, 22.5, 30.0, 45.0, 60.0, 80.0])
    def test_water_over_the_whole_line_at_every_angle(self, angle):
        """The terrain's cells are split on one diagonal: across a diagonal
        stream the ground between two floor vertices is read from the two
        beside them. Every 0.25 m along a straight stream the water stands
        at least 0.3 m over the ground (a one-vertex floor: -0.16 m at 45)."""
        cell, n = 2.0, 201
        size = ((n - 1) * cell,) * 2
        r, c = np.indices((n, n))
        xm, zm = c * cell, (n - 1 - r) * cell
        ground = 30 + 0.02 * zm + 0.5 * value_noise(xm.ravel(), zm.ravel(), 60.0, 7).reshape(n, n)
        a = math.radians(angle)
        pts = [[200 + math.sin(a) * s + 0.37, 200 + math.cos(a) * s + 0.21]
               for s in np.linspace(140, -140, 30)]
        fc = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": {"type": "LineString", "coordinates": pts},
            "properties": {"water_type": "stream"}}]}
        profiles: list = []
        carved, _ = carve_flowing_water(ground, fc, (0, 0, *size), cell, profiles_out=profiles)
        p = profiles[0]
        level = p["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M
        x = p["px"][:, 0] * cell
        z = (n - 1 - p["px"][:, 1]) * cell
        along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))))
        s = np.arange(25.0, along[-1] - 25.0, 0.25)
        depth = np.interp(s, along, level) - sample_surface_local(
            carved, np.interp(s, along, x), np.interp(s, along, z), size)
        assert depth.min() >= 0.3, (angle, depth.min())

    def test_what_keeps_out_of_the_water_follows_it(self):
        """Trees and buildings keep out of the water as wide as it now is:
        3 m from the line on the 2 m grid (4 m before)."""
        assert stream_water_half_width_m(2.0) == pytest.approx(3.0)
