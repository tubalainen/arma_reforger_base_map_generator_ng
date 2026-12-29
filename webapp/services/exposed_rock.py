"""Mapped bedrock as ground paint, from any source (#878).

A provider hands over polygons with a class (``config.surfaces.
EXPOSED_ROCK_SHARE``). An outline that is the rock itself is painted whole by
the surface masks. The other classes say that rock comes to the day *somewhere*
in the outline, so only a share of it is painted, in patches where bedrock does
show: on the knolls, the edges and the steeper ground.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from config.surfaces import (
    EXPOSED_ROCK_SHARE,
    OUTCROP_COARSE_M,
    OUTCROP_CONVEX_RANGE_M,
    OUTCROP_CONVEX_WEIGHT,
    OUTCROP_EDGE,
    OUTCROP_FINE_M,
    OUTCROP_NOISE_WAVELENGTHS_M,
    OUTCROP_NOISE_WEIGHT,
    OUTCROP_SLOPE_WEIGHT,
)
from services.grass_variety import raster_axes_m, value_noise
from services.utils.tiles import for_row_strips, strip_rows

# Cells the cut is read from; a class with more is sampled evenly.
_CUT_SAMPLE = 4_000_000


def outcrop_score(
    elevation: np.ndarray, slope: np.ndarray, bounds, cell_size_m: float,
) -> np.ndarray:
    """How likely bedrock is to show at each cell, float32, no unit: higher on
    convex and steep ground, with noise so that no patch follows a contour."""
    h, w = elevation.shape
    fine = OUTCROP_FINE_M / cell_size_m
    coarse = OUTCROP_COARSE_M / cell_size_m
    pad = int(np.ceil(4 * coarse)) + 1            # past the filter's reach
    xs, ys = raster_axes_m(bounds, w, h, cell_size_m)
    score = np.empty((h, w), dtype=np.float32)

    def strip(r0, r1):
        top, bottom = max(0, r0 - pad), min(h, r1 + pad)
        here = slice(r0 - top, r1 - top)
        ground = elevation[top:bottom].astype(np.float32)
        convex = (ndimage.gaussian_filter(ground, fine, mode="nearest")
                  - ndimage.gaussian_filter(ground, coarse, mode="nearest"))[here]
        steep = ndimage.gaussian_filter(
            slope[top:bottom].astype(np.float32), fine, mode="nearest")[here]
        noise = sum(
            weight * value_noise(xs, ys[r0:r1], wavelength, f"outcrop-{wavelength:g}")
            for wavelength, weight in OUTCROP_NOISE_WAVELENGTHS_M
        )
        score[r0:r1] = (
            np.clip(convex, *OUTCROP_CONVEX_RANGE_M) * OUTCROP_CONVEX_WEIGHT
            + steep * OUTCROP_SLOPE_WEIGHT + noise * OUTCROP_NOISE_WEIGHT
        )

    for_row_strips(h, max(strip_rows(w, 32), 2 * pad), strip)
    return score


def outcrop_weight(score: np.ndarray, ground: np.ndarray, share: float) -> np.ndarray:
    """The rock's weight, 0..1 (float32), on ``ground`` (bool): the ``share``
    of it with the highest score, with a soft edge."""
    weight = np.zeros(ground.shape, dtype=np.float32)
    values = score[ground]
    if not values.size or share <= 0.0:
        return weight
    step = max(1, values.size // _CUT_SAMPLE)
    cut = float(np.quantile(values[::step], 1.0 - min(share, 1.0)))
    t = np.clip((values - cut + OUTCROP_EDGE) / (2.0 * OUTCROP_EDGE), 0.0, 1.0)
    weight[ground] = t * t * (3.0 - 2.0 * t)
    return weight


def outcrops_by_class(
    binaries: dict[str, np.ndarray], free: np.ndarray, elevation: np.ndarray,
    slope: np.ndarray, bounds, cell_size_m: float, park=lambda array: array,
) -> dict[str, np.ndarray]:
    """``{class: weight}`` for the classes painted in patches, on ``free``
    ground. Where outlines overlap the class with the larger share decides.
    ``park`` takes each weight as it is made (the masks' spill, #739)."""
    classes = sorted(
        (c for c, b in binaries.items() if b.any() and EXPOSED_ROCK_SHARE[c] < 1.0),
        key=lambda c: -EXPOSED_ROCK_SHARE[c],
    )
    if not classes:
        return {}
    score = park(outcrop_score(elevation, slope, bounds, cell_size_m))
    left = free.copy()
    out = {}
    for name in classes:
        ground = binaries[name] & left
        left &= ~binaries[name]
        out[name] = park(outcrop_weight(score, ground, EXPOSED_ROCK_SHARE[name]))
    return out
