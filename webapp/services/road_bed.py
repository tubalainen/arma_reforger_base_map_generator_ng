"""
The road bed: level ground under every road, at the road's own height (#317).

A road in Enfusion is a strip of mesh laid along a spline. It does not drape
over the terrain: across its width it is flat, at the height of the spline.
When a road is regenerated in the World Editor the engine levels the terrain
to it. A scripted build does not (ENFUSION_CONTRACT 11.22), and neither does a
spline nobody has attached a generator to yet, so on a generated map nothing
ever did. The heightmap smoothed the ground *along* roads but left the slope
*across* them, and on 82 % of the road length of the reference map the
ground on one side stood above the road's edge. Grass grows there.

The control is the one street the editor itself levelled on that map, read
back from the saved terrain tiles: terrain equal to the road's height to
within one height step (3 cm), flat to 6-7 m from the centre line of a 12 m
road, natural again by about 11 m. This module writes the same shape into the
heightmap before it is exported.

How:

1. The bed's height along a road is the natural ground on the centre line,
   smoothed along the road network. Roads that meet share that height where
   they meet, because the smoothing runs over the rasterised network and not
   over one road at a time; where they differ in class, the more important
   road sets it.
2. That height is carried sideways, so the bed is level across the road.
3. The ground takes the bed's height across the road as built
   (``config.roads.ROAD_PREFAB_GEOMETRY``, not the OSM width) plus a margin,
   and blends back to the natural ground over a shoulder.

The spline is not given a height here. It reads its heights from the finished
heightmap afterwards (``CoordinateTransformer.transform_points``), so there
is one source for both and they cannot drift apart through the plot levelling,
the datum shift or the 16-bit encoding that follow.

Left alone, on purpose: water and its banks (the water step has already
carved them, and a bed across a stream would be a dam), and ways tagged as a
bridge or a tunnel (a bed there would be an embankment across the valley or a
trench through the hill). A road therefore still dips into a carved stream it
crosses. Bridges are their own piece of work.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_BED_PROFILE_SIGMA_M,
    ROAD_BED_RANK_WEIGHT,
    ROAD_CLASS_RANK,
    ROAD_BED_SHOULDER_M,
    ROAD_BED_SPREAD_SIGMA_M,
    ROAD_BED_WATER_FEATHER_M,
    ROAD_STREET_CLASSES,
    ROAD_SURFACE_PROP,
)
from services.road_topology import road_rank
from services.utils.parallel import parallel_gaussian_filter
from services.utils.rasterize import _clip_polyline

logger = logging.getLogger(__name__)

# Below this much kernel weight there is no road near enough to give a height.
_MIN_WEIGHT = 1e-12
_LEAST_IMPORTANT_RANK = max(ROAD_CLASS_RANK.values())


def _is_structure(props: dict) -> bool:
    """A way on a bridge or in a tunnel: not on the ground."""
    for key in ("bridge", "tunnel"):
        value = props.get(key)
        if value not in (None, "", "no", False):
            return True
    return False


def _built_width_m(feature: dict) -> Optional[float]:
    """Width of the road that will be built along ``feature``; ``None`` when
    the feature was never classified (it then gets no bed)."""
    from services.road_processor import feature_built_width_m

    if ROAD_SURFACE_PROP not in (feature.get("properties") or {}):
        return None
    try:
        return feature_built_width_m(feature)
    except (KeyError, TypeError, ValueError):
        return None


def half_width_px(width_m: float, cell_size_m: float, extra_m: float = 0.0) -> int:
    """Half-width in cells of the drawn line that covers ``width_m / 2 +
    extra_m`` to each side of a centre line. A line ``2 n + 1`` cells wide
    reaches ``n + 0.5`` cells from the row of cells the centre line runs
    through."""
    return max(0, math.ceil((width_m / 2.0 + extra_m) / cell_size_m - 0.5))


def road_pixel_lines(
    road_features: Optional[dict],
    transformer,
    shape: tuple[int, int],
) -> list[tuple[dict, list[list[tuple[int, int]]]]]:
    """Each LineString of ``road_features`` (WGS84) as runs of pixels on a
    north-up vertex raster of ``shape`` spanning the terrain, clipped to it.

    Uses the mapping ``transform_points`` samples spline heights with, so a
    bed is cut exactly where the spline will read its height.
    """
    rows, cols = shape
    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return []
    width_m, depth_m = size
    out = []
    for feature in (road_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
        local_x, local_z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        px = local_x / width_m * (cols - 1)
        py = (rows - 1) - local_z / depth_m * (rows - 1)
        runs = _clip_polyline(list(zip(px.tolist(), py.tolist())), cols, rows)
        if runs:
            out.append((feature, runs))
    return out


def _draw(shape: tuple[int, int], lines, width_of, level_of=None) -> np.ndarray:
    """Raster of ``lines``, each drawn ``width_of(feature)`` cells wide
    (``None`` skips the feature).

    Boolean by default. With ``level_of`` the result is uint8 and each cell
    holds the highest ``level_of(feature)`` (1-255) of the lines through it.
    """
    rows, cols = shape
    image = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(image)
    if level_of is not None:
        lines = sorted(lines, key=lambda item: level_of(item[0]))
    for feature, runs in lines:
        width = width_of(feature)
        if width is None:
            continue
        fill = 255 if level_of is None else int(level_of(feature))
        for run in runs:
            draw.line(run, fill=fill, width=int(width))
            if width > 2:
                # ImageDraw leaves a notch on the outside of every bend of a
                # wide line. A disc on each vertex closes it.
                radius = (width - 1) / 2.0
                for x, y in run:
                    draw.ellipse(
                        (x - radius, y - radius, x + radius, y + radius), fill=fill,
                    )
    raster = np.asarray(image)
    return raster > 0 if level_of is None else raster.copy()


def _level(feature: dict) -> int:
    """1 for the least important road class, rising with importance."""
    highway = (feature.get("properties") or {}).get("highway")
    return _LEAST_IMPORTANT_RANK - road_rank(highway) + 1


def build_road_bed(
    elevation: np.ndarray,
    road_features: Optional[dict],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[dict]]:
    """Level the ground under the roads of ``road_features``.

    Args:
        elevation: the terrain raster, north-up, one value per vertex.
        road_features: classified roads in WGS84
            (``road_processor.build_network`` or ``classify_road_features``).
        transformer: the terrain's ``CoordinateTransformer``.
        cell_size_m: metres per raster cell.
        protect_mask: cells that keep their height whatever runs over them
            (water). The bed stays ``ROAD_BED_WATER_FEATHER_M`` away from
            them and fades in after that.

    Returns ``(elevation, stats)``. ``stats`` is ``None`` when there was
    nothing to do, and then ``elevation`` is the array that was passed in.
    ``stats["flat"]`` and ``stats["street_flat"]`` are boolean rasters of the
    cells that now carry a road's height (all roads / streets only); the
    caller pops them before the stats go anywhere.
    """
    shape = elevation.shape
    lines = [
        (feature, runs)
        for feature, runs in road_pixel_lines(road_features, transformer, shape)
        if not _is_structure(feature.get("properties") or {})
        and _built_width_m(feature) is not None
    ]
    if not lines:
        return elevation, None

    # Water and its banks: the bed has no strength there, takes no height
    # from there, and fades in over the next cells.
    keep = None
    if protect_mask is not None and protect_mask.any():
        feather_px = max(1, math.ceil(ROAD_BED_WATER_FEATHER_M / cell_size_m))
        grown = ndimage.binary_dilation(protect_mask.astype(bool), iterations=feather_px)
        keep = np.where(grown, np.float32(0.0), np.float32(1.0))
        fade = 2
        for step in range(1, fade + 1):
            wider = ndimage.binary_dilation(grown)
            keep[wider & ~grown] = step / (fade + 1.0)
            grown = wider
        del grown, wider

    # Centre lines, each cell weighted by the importance of the road through
    # it. Where roads of different classes meet or run side by side the more
    # important one sets the height and the lesser one is graded onto it over
    # the next 10-15 m: a track climbing a slope does not lift the edge of
    # the road it joins. Roads of one class average.
    levels = _draw(shape, lines, lambda f: 1, level_of=_level)
    if keep is not None:
        levels[keep <= 0] = 0
    if not levels.any():
        return elevation, None
    weight = (np.float32(ROAD_BED_RANK_WEIGHT) ** np.arange(
        _LEAST_IMPORTANT_RANK + 2, dtype=np.float32,
    ))
    weight[0] = 0.0
    weight = weight[levels]
    del levels

    # --- 1. the bed's height along the network ---------------------------
    # Normalised convolution over centre-line cells only: each of them gets
    # the Gaussian mean of the natural heights of the centre-line cells
    # around it. Along one road that is a smoothing along the road; where
    # roads meet, they average into one height.
    base = float(np.mean(elevation))
    sigma_profile = max(ROAD_BED_PROFILE_SIGMA_M / cell_size_m, 0.5)
    profile = parallel_gaussian_filter(
        (elevation.astype(np.float32) - np.float32(base)) * weight, sigma=sigma_profile,
    )
    profile_weight = parallel_gaussian_filter(weight, sigma=sigma_profile)
    np.divide(profile, profile_weight, out=profile, where=profile_weight > _MIN_WEIGHT)
    profile *= weight          # weighted heights on the centre lines, 0 elsewhere
    del profile_weight

    # --- 2. carried sideways ---------------------------------------------
    # The same operation with a narrow kernel and a long tail: a cell beside
    # the road takes the height of the stretch of centre line nearest to it.
    # A Gaussian is separable, so on a straight road every cell of a
    # cross-section gets exactly the same value: the bed is level across.
    margin = ROAD_BED_MARGIN_M
    rings = max(1, math.ceil(ROAD_BED_SHOULDER_M / cell_size_m))
    widest = max(_built_width_m(f) for f, _ in lines)
    reach_px = half_width_px(widest, cell_size_m, margin) + rings + 2
    sigma_spread = max(ROAD_BED_SPREAD_SIGMA_M / cell_size_m, 0.5)
    truncate = max(4.0, reach_px / sigma_spread)
    bed = parallel_gaussian_filter(profile, sigma=sigma_spread, truncate=truncate)
    bed_weight = parallel_gaussian_filter(weight, sigma=sigma_spread, truncate=truncate)
    del profile, weight
    defined = bed_weight > _MIN_WEIGHT
    np.divide(bed, bed_weight, out=bed, where=defined)
    del bed_weight
    bed += np.float32(base)

    # --- 3. how strongly each cell takes it --------------------------------
    def _flat_width(feature):
        return 2 * half_width_px(_built_width_m(feature), cell_size_m, margin) + 1

    flat = _draw(shape, lines, _flat_width)
    strength = flat.astype(np.float32)
    for ring in range(1, rings + 1):
        grown = _draw(shape, lines, lambda f, r=ring: _flat_width(f) + 2 * r)
        np.maximum(strength, grown * np.float32(1.0 - ring / (rings + 1.0)), out=strength)
        del grown
    strength *= defined

    if keep is not None:
        strength *= keep
        flat &= keep >= 1.0

    touched = strength > 0
    if not touched.any():
        return elevation, None

    # Only the cells the bed reaches are written, in the raster's own type:
    # everything else comes back bit for bit.
    change = (bed - elevation.astype(np.float32)) * strength
    result = elevation.copy()
    result[touched] += change[touched].astype(elevation.dtype)

    street_lines = [
        (f, runs) for f, runs in lines
        if (f.get("properties") or {}).get("highway") in ROAD_STREET_CLASSES
    ]
    street_flat = _draw(shape, street_lines, _flat_width) & flat if street_lines else np.zeros(shape, bool)

    moved = np.abs(change[touched])
    stats = {
        "roads": len(lines),
        "cells_levelled": int(flat.sum()),
        "cells_changed": int((moved > 0.005).sum()),
        "share_of_terrain": float(touched.mean()),
        "max_cut_m": float(max(0.0, -change.min())),
        "max_fill_m": float(max(0.0, change.max())),
        "p95_change_m": float(np.percentile(moved, 95)) if moved.size else 0.0,
        "flat": flat,
        "street_flat": street_flat,
    }
    return result, stats
