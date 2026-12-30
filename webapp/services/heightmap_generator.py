"""
Heightmap generation, refinement, and export.

Merges:
- generate_heightmap_from_array() from app/services/heightmap.py (cleaner API)
- flatten_roads_in_heightmap() from app/ (uses ndimage properly)
- flatten_water_in_heightmap() from app/ (labels connected water regions)
- nodata interpolation from webapp/ (nearest-neighbour via EDT indices)
- 8-bit preview generation from webapp/
- save_heightmap_png/asc/metadata from app/
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

# Rasterization utilities live in the shared utils module.
# Re-exported here for backward compatibility (surface_mask_generator imports from here).
from services.utils.rasterize import rasterize_features_to_mask  # noqa: F401
from services.utils.cpu_budget import cpu_budget
from services.utils.parallel import (
    parallel_edt,
    parallel_gaussian_filter,
    parallel_zoom,
)
from config.enfusion import snap_to_tile_multiple, pick_clean_height_scale
from config.lakes import (
    LAKE_MAX_DEPTH_M,
    LAKE_SHORE_BLEND_PX,
    LAKE_SHORE_SLOPE_M_PER_M,
    LAKE_SURFACE_BELOW_LEVEL_M,
    SEA_DROPOFF_SLOPE_M_PER_M,
    SEA_FULL_DEPTH_DISTANCE_M,
    SEA_MAX_DEPTH_M,
    SEA_MIN_AREA_FRACTION,
    SEA_MIN_DEPTH_M,
    SEA_MUST_TOUCH_MAP_EDGE,
    SEA_SHELF_DEPTH_M,
    SEA_SHELF_WIDTH_M,
)

logger = logging.getLogger(__name__)


class ElevationTruncatedError(Exception):
    """Raised when the WCS elevation data appears silently truncated.

    Some WCS endpoints (e.g. Poland's geoportal) return valid TIFF files
    with correct dimensions but only partial elevation data.  The unfilled
    portion is near-zero, producing broken heightmaps.

    When this is raised the caller should fall back to a lower-resolution
    global source (e.g. OpenTopography Copernicus DEM 30 m).
    """


# ---------------------------------------------------------------------------
# GeoTIFF to array with nodata interpolation
# ---------------------------------------------------------------------------

def geotiff_to_array(geotiff_bytes: bytes) -> tuple[np.ndarray, dict]:
    """
    Convert GeoTIFF bytes to numpy array and metadata.
    Handles nodata values by interpolating from nearest valid neighbours.

    Returns:
        (elevation_array, metadata_dict)
    """
    import rasterio
    from rasterio.io import MemoryFile

    # Validate input data
    if not geotiff_bytes:
        raise ValueError("Empty GeoTIFF data provided")

    if len(geotiff_bytes) < 8:
        raise ValueError(f"GeoTIFF data too small ({len(geotiff_bytes)} bytes)")

    # Check for valid TIFF magic bytes
    if geotiff_bytes[:4] not in (b"II*\x00", b"MM\x00*"):
        first_bytes = geotiff_bytes[:8].hex()
        logger.error(f"Invalid TIFF magic bytes. First 8 bytes: {first_bytes}")

        # Check if this is an XML error response
        if geotiff_bytes.startswith(b"<?xml") or geotiff_bytes.startswith(b"<"):
            try:
                xml_preview = geotiff_bytes[:500].decode('utf-8', errors='replace')
                logger.error(f"Response appears to be XML (likely a WCS error): {xml_preview}")
                raise ValueError(
                    f"Elevation service returned an XML error instead of a GeoTIFF. "
                    f"This usually indicates invalid credentials, incorrect parameters, or service unavailability. "
                    f"Check the logs for the full error message."
                )
            except:
                pass

        raise ValueError(
            f"Data does not appear to be a valid TIFF file. "
            f"Expected TIFF magic bytes (II*\\x00 or MM\\x00*), "
            f"got: {first_bytes}"
        )

    logger.debug(f"Opening GeoTIFF from memory ({len(geotiff_bytes)} bytes)")

    try:
        with MemoryFile(geotiff_bytes) as memfile:
            with memfile.open() as dataset:
                elevation = dataset.read(1).astype(np.float32)
                metadata = {
                    "crs": str(dataset.crs),
                    "transform": dataset.transform,
                    "width": dataset.width,
                    "height": dataset.height,
                    "bounds": dataset.bounds,
                    "nodata": dataset.nodata,
                    "resolution": dataset.res,
                }
    except Exception as e:
        logger.error(f"Failed to read GeoTIFF: {e}")
        logger.error(f"Data size: {len(geotiff_bytes)} bytes, first 100 bytes: {geotiff_bytes[:100].hex()}")
        raise

    # Interpolate nodata values using nearest-neighbour.
    # Always check for NaN even when the GeoTIFF has no explicit nodata value
    # (e.g. some STAC providers don't set nodata in the profile but still
    # produce NaN for void/sea areas after reprojection).
    nodata_val = metadata["nodata"]
    if nodata_val is not None:
        nodata_mask = (elevation == nodata_val) | np.isnan(elevation)
    else:
        nodata_mask = np.isnan(elevation)

    n_nodata = int(np.count_nonzero(nodata_mask))
    if n_nodata and n_nodata < nodata_mask.size:
        # Exact nearest-neighbour fill via the EDT's index output.
        # The previous NearestNDInterpolator built a Python list of one tuple
        # per *valid* pixel and a KD-tree over all of them — ~25 million points
        # on a 4993x4993 DEM, minutes of work and gigabytes of RAM to patch a
        # handful of voids. The EDT gives the same nearest source pixel for
        # every hole (verified: identical distances, only equidistant ties
        # break differently) at a cost that depends on the raster, not on how
        # many valid pixels surround it.
        nearest = ndimage.distance_transform_edt(
            nodata_mask, return_distances=False, return_indices=True,
        )
        elevation[nodata_mask] = elevation[
            nearest[0][nodata_mask], nearest[1][nodata_mask]
        ]
        del nearest
        logger.info(f"Interpolated {n_nodata} nodata pixels")

    # Safety check 1: detect implausible elevation ranges.
    # Real-world elevation spans from ~-430 m (Dead Sea) to ~8849 m (Everest).
    # For a typical Arma map selection (< 30 km), a range > 5000 m is almost
    # certainly corrupt — e.g. leaked nodata sentinel values (-9999) or
    # sea-floor bathymetry from coastal STAC tiles.
    elev_min = float(np.nanmin(elevation))
    elev_max = float(np.nanmax(elevation))
    elev_range = elev_max - elev_min
    if elev_range > 5000:
        msg = (
            f"DEM has implausible elevation range: {elev_min:.1f}m to "
            f"{elev_max:.1f}m (range: {elev_range:.0f}m). "
            f"This likely indicates corrupt nodata/sea values in the source data."
        )
        logger.error(msg)
        raise ElevationTruncatedError(msg)

    # Safety check 2: detect silently truncated responses where the WCS
    # server returned the correct image dimensions but only filled a
    # small corner with real data (rest is near-zero).  This happens
    # with some national WCS endpoints (e.g. Poland's geoportal) when
    # the requested area exceeds an undocumented size limit.
    #
    # Coastal/ocean selections are exempt: COP30 and similar global DEMs store
    # ocean pixels at exactly 0.0 m (sea level), not as nodata, so a coastal
    # area with 60-70% ocean coverage will legitimately hit the 50% threshold.
    # We distinguish truncation from ocean by the *quality* of the land pixels,
    # not how many there are: realistic elevation variation (std > 0.5 m) and a
    # summit a couple of metres above sea level. Truncated responses have
    # almost no valid data and/or zero variance.
    #
    # The land-fraction floor used to be 10%, which rejected small islands
    # outright: a 3.6 km selection around Isla Grosa (ES) is 97.4% ocean and
    # 2.6% island, and generation aborted with "select an area with sufficient
    # land coverage". That was defensible when island maps were not really
    # supported; v1.16.0 ships sea bathymetry specifically for them, so an
    # island has to be a legal selection. The floor is now 0.5% — enough to
    # still catch a response with essentially no data — and the variation and
    # summit checks do the real discrimination.
    total_pixels = elevation.size
    near_zero_count = np.sum(np.abs(elevation) < 0.01)
    near_zero_pct = near_zero_count / total_pixels * 100
    if near_zero_pct > 50:
        non_zero = elevation[np.abs(elevation) >= 0.01]
        non_zero_pct = non_zero.size / total_pixels * 100
        land_std = float(np.std(non_zero)) if non_zero.size > 0 else 0.0
        land_max = float(np.max(non_zero)) if non_zero.size > 0 else 0.0
        if non_zero_pct >= 0.5 and land_std > 0.5 and land_max > 2.0:
            # Land pixels look like real terrain → coastal/island area.
            logger.warning(
                f"DEM has {near_zero_pct:.1f}% near-zero pixels, but "
                f"{non_zero_pct:.1f}% are valid land data (std={land_std:.1f}m, "
                f"max={land_max:.1f}m). Treating as coastal/island area, not "
                f"truncated."
            )
        else:
            msg = (
                f"DEM appears truncated: {near_zero_pct:.1f}% of pixels are "
                f"near-zero ({near_zero_count}/{total_pixels}), and the "
                f"remaining {non_zero_pct:.2f}% do not look like land "
                f"(std={land_std:.2f} m, max={land_max:.1f} m). The elevation "
                f"API silently returned incomplete data."
            )
            logger.error(msg)
            raise ElevationTruncatedError(msg)

    logger.info(
        f"DEM: {elevation.shape}, "
        f"range: {np.nanmin(elevation):.1f} - {np.nanmax(elevation):.1f} m"
    )
    return elevation, metadata


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_dem(
    elevation: np.ndarray,
    metadata: dict,
    target_resolution_m: float,
    target_size: Optional[int | tuple[int, int]] = None,
) -> tuple[np.ndarray, dict]:
    """
    Resample DEM to target resolution or exact pixel dimensions.

    Args:
        elevation: Input elevation array
        metadata: DEM metadata with resolution info
        target_resolution_m: Target resolution in metres
        target_size: If set, resize to these dimensions.
            - int: square (size x size)
            - tuple (size_x, size_z): non-square (width x height)

    Returns:
        (resampled_elevation, updated_metadata)
    """
    if target_size:
        if isinstance(target_size, tuple):
            size_x, size_z = target_size
        else:
            size_x = size_z = target_size
        zoom_y = size_z / elevation.shape[0]
        zoom_x = size_x / elevation.shape[1]
        elevation = parallel_zoom(elevation, (zoom_y, zoom_x), order=3)
        metadata["width"] = size_x
        metadata["height"] = size_z
    else:
        current_res = metadata.get("resolution", (30, 30))
        if isinstance(current_res, tuple):
            current_res_m = abs(current_res[0])
        else:
            current_res_m = abs(current_res)

        if current_res_m > 0 and target_resolution_m > 0:
            zoom_factor = current_res_m / target_resolution_m
            if abs(zoom_factor - 1.0) > 0.01:
                elevation = parallel_zoom(elevation, zoom_factor, order=3)
                metadata["width"] = elevation.shape[1]
                metadata["height"] = elevation.shape[0]
                metadata["resolution"] = (target_resolution_m, target_resolution_m)

    logger.info(f"Resampled DEM to {elevation.shape}")
    return elevation, metadata


# ---------------------------------------------------------------------------
# Core heightmap conversion (from app/services/heightmap.py)
# ---------------------------------------------------------------------------

def compute_land_datum(
    elevation: np.ndarray,
    water_mask: np.ndarray | None = None,
) -> float:
    """
    The absolute elevation, in metres, that should become world **Y = 0** in the
    World Editor — the lowest *land* point (issue #165).

    Before this existed, heightmaps were exported as absolute metres above sea
    level. That is correct for a coastal map, where the lowest land already sits
    at ~0 m and meets the engine's ocean plane. It is wrong for an inland map:
    Frösön sits in Storsjön at ~292 m, so the whole terrain imported 292 m above
    the ocean plane and floated in the sky.

    Carved lake and sea beds are excluded, otherwise the datum would be the
    bottom of the deepest water body and every piece of land would still float —
    made worse by v1.8.0, which deepened lakes from 8 m to 15 m.

    Returns the global minimum when there is no land at all (an all-water tile),
    which reproduces the previous behaviour rather than failing.

    The mask is coerced to bool before inversion. Every rasterizer in
    `services/utils/rasterize.py` returns uint8 0/1, and `~uint8` is 254/255 —
    integer *values*, not a boolean mask — so `elevation[~mask]` silently
    became fancy indexing and tried to allocate an (N, N, N) array (issue #183).
    """
    if water_mask is not None and water_mask.shape == elevation.shape and water_mask.any():
        land = elevation[~water_mask.astype(bool)]
        if land.size:
            return float(np.min(land))
        logger.warning(
            "Land datum: every pixel is water — falling back to the global "
            "minimum, so the terrain will sit at the deepest point"
        )
    return float(np.min(elevation))


def generate_heightmap_from_array(
    elevation: np.ndarray,
    nodata: float | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Convert a float elevation array to a 16-bit heightmap.

    Returns:
        (uint16_array, metadata) where metadata contains min/max/scale info.
    """
    valid_mask = np.ones_like(elevation, dtype=bool)
    if nodata is not None:
        valid_mask = ~np.isnan(elevation) & (elevation != nodata)

    valid_data = elevation[valid_mask]
    if valid_data.size == 0:
        return np.zeros_like(elevation, dtype=np.uint16), {
            "min_elevation": 0, "max_elevation": 0,
            "elevation_range": 0, "height_scale": 0, "height_offset": 0,
            "dialog_height_scale": pick_clean_height_scale(0.0, 0.0),
            "width": elevation.shape[1], "height": elevation.shape[0],
        }

    min_elev = float(np.min(valid_data))
    max_elev = float(np.max(valid_data))
    elev_range = max(max_elev - min_elev, 0.01)

    normalized = np.zeros_like(elevation, dtype=np.float32)
    normalized[valid_mask] = (elevation[valid_mask] - min_elev) / elev_range * 65535.0
    normalized[~valid_mask] = 0
    heightmap = np.clip(normalized, 0, 65535).astype(np.uint16)

    height_scale = elev_range / 65535.0

    metadata = {
        "min_elevation": min_elev,
        "max_elevation": max_elev,
        "elevation_range": elev_range,
        # Encoding scale: round-trips the normalised 16-bit grid back to absolute
        # metres when writing the .asc (do NOT show this to the user — #142).
        "height_scale": height_scale,
        "height_offset": min_elev,
        # Dialog scale: the clean value the user types into the "New Terrain"
        # dialog. Defaults to the engine default (0.03125) per Atlas 2 (#142).
        "dialog_height_scale": pick_clean_height_scale(min_elev, max_elev),
        "width": heightmap.shape[1],
        "height": heightmap.shape[0],
    }
    return heightmap, metadata


# ---------------------------------------------------------------------------
# Heightmap refinement (from app/services/heightmap.py)
# ---------------------------------------------------------------------------

def flatten_roads_in_heightmap(
    elevation: np.ndarray,
    road_mask: np.ndarray,
    road_width_px: int = 5,
    smooth_radius: int = 10,
) -> np.ndarray:
    """
    Flatten terrain under roads and smooth transitions.

    Uses ndimage for efficient morphological operations:
    - Dilate road mask to cover road width
    - Gaussian-smooth the elevation
    - Blend smoothed elevation into the road corridor
    """
    if road_mask.sum() == 0:
        return elevation

    result = elevation.copy()

    struct = ndimage.generate_binary_structure(2, 1)
    dilated = ndimage.binary_dilation(road_mask, struct, iterations=road_width_px)

    # Smooth road elevation (multi-threaded)
    road_smooth = parallel_gaussian_filter(elevation, sigma=smooth_radius)

    # Blend: road areas get smoothed elevation, transition zone blends
    blend_mask = parallel_gaussian_filter(dilated.astype(np.float32), sigma=smooth_radius)
    blend_mask = np.clip(blend_mask, 0, 1)

    result = elevation * (1 - blend_mask) + road_smooth * blend_mask
    return result


_RIVER_WATER_TYPES = ("river", "stream", "canal", "ditch", "drain")

# The polygons the lake pass carves as standing water: every
# ``natural=water`` area, whatever kind of water it is. A river drawn as
# an area is one of them (``water_type: river`` with ``natural: water``).
# The forest planter keeps its trees off the same polygons (#308), so
# the filter lives here once.
STANDING_WATER_TAGS = {
    "natural": ["water"],
    "water_type": ["lake", "pond", "reservoir", "water", "basin"],
}


from services.stream_crossings import is_covered  # noqa: E402


def _rasterize_river_mask(
    water_features: dict,
    width: int,
    height: int,
    bbox_wgs84: tuple[float, float, float, float],
    pixel_size_m: float,
    water_types: tuple = _RIVER_WATER_TYPES,
    vertices: bool = False,
) -> np.ndarray:
    """Rasterize OSM river/stream/canal LineStrings as a buffered band mask
    (only ``water_types``, all flowing lines by default)."""
    from services.feature_extractor import _estimate_river_width
    from services.utils.rasterize import rasterize_lines_per_feature_width

    def _half_width_px(feature: dict) -> int:
        water_type = (feature.get("properties", {}) or {}).get("water_type", "")
        width_m = _estimate_river_width(water_type)
        return max(1, int(round(width_m / (2.0 * pixel_size_m))))

    def _is_river(feature: dict) -> bool:
        props = feature.get("properties", {}) or {}
        # #336: a stretch OSM puts under ground is not open water.
        return props.get("water_type", "") in water_types and not is_covered(props)

    return rasterize_lines_per_feature_width(
        water_features,
        width,
        height,
        bbox_wgs84,
        buffer_px_fn=_half_width_px,
        filter_fn=_is_river,
        vertices=vertices,
    )


def terrain_raster_bounds(metadata: dict, transformer=None):
    """Bounds to rasterise features against, matching the elevation array.

    With a transformer the array is the terrain rectangle in the projected CRS,
    so features must be projected too (``project_features_to_terrain``) and the
    bounds are that rectangle. Without one, fall back to the DEM's own WGS84
    bounds — the pre-#203 behaviour, still used by callers that have no CRS.
    """
    if transformer is not None and metadata.get("warped_to_terrain"):
        return metadata["bounds"]
    return dem_bbox_wgs84(metadata)


def project_features_to_terrain(features: dict, transformer):
    """Re-project a GeoJSON FeatureCollection into the terrain's CRS.

    The rasterisers map a coordinate to a pixel with
    ``(x - min_x) / range * width`` — arithmetic that does not care whether the
    numbers are degrees or metres, only that they share the raster's CRS. So
    the cheapest correct way to rasterise into a projected raster is to project
    the features once and hand the rasteriser projected bounds.
    """
    if transformer is None or not features:
        return features

    to_crs = getattr(transformer, "_transformer_to_local", None)
    if to_crs is None:
        return features

    import copy

    out = copy.deepcopy(features)

    def _conv(coords):
        if (
            isinstance(coords, (list, tuple))
            and len(coords) >= 2
            and isinstance(coords[0], (int, float))
        ):
            x, y = to_crs.transform(float(coords[0]), float(coords[1]))
            return [x, y]
        return [_conv(c) for c in coords]

    for feat in out.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("coordinates") is not None:
            geom["coordinates"] = _conv(geom["coordinates"])
    return out


# Share of the terrain rectangle the DEM's own footprint must cover before
# the warp is trusted (#395, audit L13). Since #274 the DEM is fetched over
# the terrain's whole WGS84 envelope, so a healthy run covers ~100%; a DEM
# georeferenced in the wrong CRS, or served for the wrong place, covers ~0%.
# Half leaves room for a source that clips at its own edge.
MIN_DEM_TERRAIN_OVERLAP = 0.5


def dem_terrain_overlap(src_bounds, src_crs: str, terrain_bounds, dst_crs: str) -> float:
    """Fraction (0..1) of the terrain rectangle that the DEM's bounds cover,
    both compared in the terrain CRS."""
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    left, bottom, right, top = transform_bounds(
        CRS.from_string(src_crs), CRS.from_string(dst_crs),
        *src_bounds, densify_pts=21,
    )
    min_x, min_y, max_x, max_y = terrain_bounds
    area = (max_x - min_x) * (max_y - min_y)
    if area <= 0:
        return 0.0
    ix = max(0.0, min(right, max_x) - max(left, min_x))
    iy = max(0.0, min(top, max_y) - max(bottom, min_y))
    return ix * iy / area


def warp_dem_to_terrain(
    elevation, metadata: dict, transformer, target_size: tuple[int, int],
):
    """Resample the DEM **into the terrain rectangle**, not just to its size.

    The old path was ``parallel_zoom`` — a plain array resize. That makes the
    heightmap cover whatever ground the DEM happened to cover, which is not the
    terrain rectangle: the DEM is fetched over the drawn WGS84 box, while roads,
    forests, water and the satellite all resolve against the projected terrain
    rectangle. The two agreed only because every other layer was scaled to fit
    (issue #203). Warping instead makes the heightmap the same rectangle as
    everything else, so the layers line up by construction rather than by
    coincidence.

    Returns ``(elevation, metadata)`` with the terrain's bounds and CRS.
    """
    import numpy as np
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    size_x, size_z = target_size
    # ``str(dataset.crs)`` of a GeoTIFF without a CRS is the string "None".
    src_crs = str(metadata.get("crs") or "").strip()
    if src_crs in ("", "None"):
        src_crs = "EPSG:4326"
    src_bounds = metadata.get("bounds")
    if src_bounds is None:
        raise ValueError("DEM metadata has no bounds; cannot warp to terrain")

    min_x, min_y, max_x, max_y = transformer.terrain_bounds_projected
    dst_crs = transformer.crs or "EPSG:4326"

    # #395 (audit L13): a DEM that does not lie under the terrain warps to
    # nothing, which _fill_edge_nodata then leaves (or smears) — a flat or
    # meaningless heightmap with no error. Raised as truncation, so the
    # caller falls back to Copernicus and flags the run.
    overlap = dem_terrain_overlap(src_bounds, src_crs, (min_x, min_y, max_x, max_y), dst_crs)
    if overlap < MIN_DEM_TERRAIN_OVERLAP:
        msg = (
            f"DEM footprint covers {overlap * 100:.0f}% of the terrain rectangle "
            f"({src_crs} -> {dst_crs}); the elevation data is not for this area"
        )
        logger.error(msg)
        raise ElevationTruncatedError(msg)

    src_transform = metadata.get("transform") or from_bounds(
        src_bounds[0], src_bounds[1], src_bounds[2], src_bounds[3],
        elevation.shape[1], elevation.shape[0],
    )
    # The vertex rule (#684): vertex ``i`` holds the ground at ``min_x + i *
    # cell``, as Enfusion reads the heightmap and as every spline is laid.
    # ``from_bounds`` puts pixel *centres* half a pixel inside its bounds, so
    # the bounds reach half a cell past the terrain on every side. Spreading
    # the pixels over the terrain rectangle itself put vertex ``i`` at
    # ``(i + 0.5) * width / size_x``: up to half a cell off at the edges.
    cell_x = (max_x - min_x) / max(1, size_x - 1)
    cell_z = (max_y - min_y) / max(1, size_z - 1)
    dst_transform = from_bounds(
        min_x - cell_x / 2.0, min_y - cell_z / 2.0,
        max_x + cell_x / 2.0, max_y + cell_z / 2.0,
        size_x, size_z,
    )

    src = np.ascontiguousarray(elevation, dtype="float32")
    dst = np.empty((size_z, size_x), dtype="float32")

    reproject(
        source=src,
        destination=dst,
        src_transform=src_transform,
        src_crs=CRS.from_string(src_crs),
        dst_transform=dst_transform,
        dst_crs=CRS.from_string(dst_crs),
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.cubic,
        num_threads=cpu_budget(),
    )

    # The terrain can extend past the DEM (snap-up margin, or a DEM that only
    # just covers the drawn box). Those cells come out NaN and get the nearest
    # real value. Not 0: that is the open sea in most models, and filling it
    # raised the whole sea to the height of the nearest shore.
    filled = _fill_edge_nodata(dst)

    metadata = dict(metadata)
    metadata["crs"] = dst_crs
    metadata["bounds"] = (min_x, min_y, max_x, max_y)
    metadata["transform"] = dst_transform
    metadata["width"] = size_x
    metadata["height"] = size_z
    metadata["warped_to_terrain"] = True
    logger.info(
        f"Warped DEM {src.shape[1]}x{src.shape[0]} ({src_crs}) -> "
        f"{size_x}x{size_z} over the terrain rectangle ({dst_crs})"
    )
    return filled, metadata


def _fill_edge_nodata(arr):
    """Replace the NaN cells a warp left past the DEM with the nearest real
    value. An exact 0 m is a height (the open sea) and is kept."""
    import numpy as np

    holes = np.isnan(arr)
    if not holes.any():
        return arr
    if holes.all():
        return np.zeros_like(arr)
    try:
        from scipy.ndimage import distance_transform_edt

        idx = distance_transform_edt(
            holes, return_distances=False, return_indices=True
        )
        return arr[tuple(idx)]
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Edge nodata fill failed ({exc}); leaving zeros")
        return np.nan_to_num(arr, nan=0.0)


def dem_bbox_wgs84(metadata: dict) -> tuple[float, float, float, float] | None:
    """The DEM's bounds as a WGS84 (west, south, east, north) tuple.

    Every rasterizer in ``services/utils/rasterize.py`` maps a GeoJSON
    coordinate to a pixel with ``(lng - west) / lng_range * width`` — it assumes
    degrees. The DEM's own bounds are in the DEM's own CRS, and only some
    providers hand us WGS84:

    * COP30 / OpenTopography deliver EPSG:4326, so bounds are already degrees.
    * **Lantmäteriet STAC Höjd delivers EPSG:5845** (SWEREF99 TM + RH2000) and
      the merge keeps that CRS, so bounds are metres — around 742354, 6470557
      for Gotska Sandön.

    Feeding those metres in as degrees put every water and road feature far
    outside the raster, where ``_coords_to_pixels`` clamped it into the corner.
    On the Gotska Sandön run the lake mask came out as **1 pixel** and the sea
    mask as zero, so no bathymetry was carved and the island was written as an
    inland map — and road flattening had silently done nothing on every Swedish
    map for as long as the Lantmäteriet path has existed.

    Returns None when the DEM carries no bounds at all.
    """
    bounds = metadata.get("bounds")
    if not bounds:
        return None
    box = (
        float(bounds.left), float(bounds.bottom),
        float(bounds.right), float(bounds.top),
    )
    crs = str(metadata.get("crs") or "").strip()
    if not crs:
        logger.warning(
            "DEM has bounds but no CRS; assuming they are already WGS84. "
            "If features land in the corner of the map, this is why."
        )
        return box
    if "4326" in crs or crs.upper() in ("EPSG:4326", "WGS84"):
        return box
    try:
        from rasterio.warp import transform_bounds

        converted = transform_bounds(crs, "EPSG:4326", *box)
        logger.info(
            f"DEM bounds converted {crs} -> EPSG:4326 for feature "
            f"rasterisation: {box[0]:.1f},{box[1]:.1f},{box[2]:.1f},{box[3]:.1f}"
            f" -> {converted[0]:.4f},{converted[1]:.4f},"
            f"{converted[2]:.4f},{converted[3]:.4f}"
        )
        return converted
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            f"Could not convert DEM bounds from {crs} to WGS84 ({exc}); "
            f"using them unchanged. Water and road masks may be misplaced."
        )
        return box


def _synthesize_sea_mask(
    water_features: dict,
    elevation: np.ndarray,
    bbox_wgs84: tuple[float, float, float, float],
    pixel_size_m: float,
    sea_level_threshold: float = 0.5,
    coast_proximity_px: int = 50,
) -> np.ndarray:
    """
    Build a sea polygon mask from OSM `natural=coastline` LineStrings + DEM.

    The coast arrives in two different shapes depending on the provider, and
    both have to work:

    * **OSM** ships it as a `natural=coastline` **LineString** (sea on the
      right), with no offshore feature to rasterize. We synthesize one by
      flood-filling low-elevation pixels from bbox-edge seeds near the line.
    * **Lantmäteriet Marktäcke** ships the sea itself as a **Polygon**
      (objekttyp 2631 → `water_type: "coastline"`). That is already the
      offshore area, so it is rasterized directly.

    Handling only the LineString form is why the sea was never detected on any
    Swedish map: an island in the Gulf of Bothnia came through with a single
    Polygon coastline feature, `rasterize_lines_per_feature_width` skipped it
    for not being a line, and the mask came back empty — so no bathymetry was
    carved and the map was treated as inland (issue #193 follow-up).

    Returns an empty mask for genuinely inland maps (no `coastline` features at
    all), which leaves the sea path a no-op.
    """
    from services.utils.rasterize import (
        rasterize_features_to_mask,
        rasterize_lines_per_feature_width,
    )

    height, width = elevation.shape

    def _is_coastline(feature: dict) -> bool:
        return (feature.get("properties", {}) or {}).get("water_type") == "coastline"

    # Polygon form: this *is* the sea, no synthesis needed.
    #
    # Restricted to Polygon/MultiPolygon on purpose. rasterize_features_to_mask
    # also strokes LineStrings, so filtering on the tag alone would draw the OSM
    # coastline *line* into the mask as a 1 px stripe — which lands on the
    # landward side of the coast as well and leaks sea into the highlands.
    polygon_only = {
        "type": "FeatureCollection",
        "features": [
            f for f in (water_features or {}).get("features", [])
            if _is_coastline(f)
            and (f.get("geometry") or {}).get("type")
            in ("Polygon", "MultiPolygon")
        ],
    }
    sea_polygons = (
        rasterize_features_to_mask(
            polygon_only, width, height, bbox_wgs84,
            filter_tags={"water_type": ["coastline"]}, vertices=True,
        ).astype(bool)
        if polygon_only["features"]
        else np.zeros((height, width), dtype=bool)
    )

    coast = rasterize_lines_per_feature_width(
        water_features,
        width,
        height,
        bbox_wgs84,
        buffer_px_fn=lambda _f: 0,  # 1-px stroke (line_width = 2*0+1 = 1)
        filter_fn=_is_coastline,
        vertices=True,
    )
    if coast.sum() == 0:
        # No line to flood-fill from; the polygon form is all we have (and on a
        # Marktäcke map it is all we need).
        return sea_polygons.astype(np.uint8)

    low = elevation <= sea_level_threshold
    edge = np.zeros_like(low, dtype=bool)
    edge[0, :] = True
    edge[-1, :] = True
    edge[:, 0] = True
    edge[:, -1] = True

    near_coast = ndimage.binary_dilation(
        coast.astype(bool), iterations=coast_proximity_px,
    )
    seed = low & edge & near_coast
    if not seed.any():
        seed = low & edge
        if not seed.any():
            return sea_polygons.astype(np.uint8)

    sea = ndimage.binary_propagation(seed, mask=low)
    return (sea | sea_polygons).astype(np.uint8)


def qualifying_sea_regions(
    sea_mask: np.ndarray,
    min_area_fraction: float = SEA_MIN_AREA_FRACTION,
    must_touch_edge: bool = SEA_MUST_TOUCH_MAP_EDGE,
) -> np.ndarray:
    """Keep only the parts of ``sea_mask`` that are genuinely open sea.

    Issue #193 asks for ocean bathymetry "only where there clearly is a larger
    body of water on the map. For all inland maps that do not have a shoreline
    (i.e. not an island) this should not apply."

    Two independent guards, both of which must hold:

    * **Area** — the region covers at least ``min_area_fraction`` of the map.
    * **Touches the map edge** — a sea continues past the selection. A water
      body that fits entirely inside the map is a lake however large it is, and
      carving a 100 m trench into a Swedish inland lake would be far worse than
      leaving it to the lake path.

    Returns a uint8 mask of the surviving regions; all-zero when none qualify,
    which is the inland case and leaves the sea path a no-op.
    """
    mask = sea_mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.uint8)

    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=np.uint8)

    total_px = mask.size
    keep = np.zeros(n + 1, dtype=bool)
    edge_ids = set()
    if must_touch_edge:
        for strip in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
            edge_ids.update(int(v) for v in np.unique(strip) if v)

    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    for idx in range(1, n + 1):
        area_ok = (sizes[idx - 1] / total_px) >= min_area_fraction
        edge_ok = (not must_touch_edge) or (idx in edge_ids)
        keep[idx] = bool(area_ok and edge_ok)

    return keep[labels].astype(np.uint8)


def carve_sea_bathymetry(
    elevation: np.ndarray,
    sea_mask: np.ndarray,
    pixel_size_m: float,
    sea_surface_m: float = 0.0,
) -> np.ndarray:
    """Carve a shelf-then-dropoff sea floor under ``sea_mask`` (issue #193).

    A sea is not a big lake. ``flatten_water_in_heightmap`` gives a lake one
    linear ramp from the shore, which on a coast produces a uniformly shallow
    dish. A real coast has a shelf you can wade and swim off, then a drop to
    depth the player never reaches:

    ```
    depth(d) = SEA_SHELF_DEPTH_M * d / SEA_SHELF_WIDTH_M            d <= shelf
               SEA_SHELF_DEPTH_M + (d - shelf) * dropoff_slope      d >  shelf
    ```

    capped per region at a ceiling interpolated between ``SEA_MIN_DEPTH_M`` and
    ``SEA_MAX_DEPTH_M`` by how far offshore that region actually reaches — the
    "dynamically to 30-100 metres" in the issue. A narrow strait does not get an
    abyss; open ocean is not capped at wading depth.

    The water *surface* is set to ``sea_surface_m`` (absolute metres, 0.0 = mean
    sea level) rather than to the lowest surrounding land, so the floor is
    genuinely below sea level and the engine's ocean plane at Y=0 sits on it.

    Returns a new array; ``elevation`` is not modified.
    """
    mask = sea_mask.astype(bool)
    if not mask.any():
        return elevation

    result = elevation.copy().astype(np.float32)

    # Distance from the nearest non-sea pixel, growing offshore. Pad with the
    # edge value so the map border is not treated as a shore: the sea continues
    # past the selection, and without this every coastal map would shoal back
    # to 0 m along all four sides (the #202 lesson, same shape).
    pad = 2
    padded = np.pad(mask, pad, mode="edge")
    dist_px = ndimage.distance_transform_edt(padded)[pad:-pad, pad:-pad]
    dist_m = dist_px * float(pixel_size_m)

    labels, n = ndimage.label(mask)
    depth = np.zeros_like(result, dtype=np.float32)

    shelf_w = max(float(SEA_SHELF_WIDTH_M), 1e-6)
    for idx in range(1, n + 1):
        region = labels == idx
        if not region.any():
            continue
        reach_m = float(dist_m[region].max())
        # Ceiling scales with how far offshore this region reaches.
        t = min(reach_m / max(float(SEA_FULL_DEPTH_DISTANCE_M), 1e-6), 1.0)
        ceiling = SEA_MIN_DEPTH_M + t * (SEA_MAX_DEPTH_M - SEA_MIN_DEPTH_M)

        d = dist_m[region]
        shelf = np.minimum(d, shelf_w) / shelf_w * SEA_SHELF_DEPTH_M
        beyond = np.maximum(d - shelf_w, 0.0) * SEA_DROPOFF_SLOPE_M_PER_M
        depth[region] = np.minimum(shelf + beyond, ceiling)

    result[mask] = float(sea_surface_m) - depth[mask]
    return result


def flatten_water_in_heightmap(
    elevation: np.ndarray,
    water_mask: np.ndarray,
    transition_px: int = 5,
    pixel_size_m: float = 2.0,
    max_depth_m: float = 8.0,
    shore_slope_m_per_m: float = 0.3,
    region_depth_map: dict[int, float] | None = None,
    level_out: np.ndarray | None = None,
    keep_mask: np.ndarray | None = None,
    surface_drop_m: float = 0.0,
) -> np.ndarray:
    """
    Set water-surface level per region and carve a depth bowl below it.

    ``level_out`` (#492), when given, is a C-ordered float array the shape of
    ``elevation``: every water pixel is set to its region's level, the
    height its shore is shaped to. ``surface_drop_m`` (#903): the water is
    written that far below the level (``LAKE_SURFACE_BELOW_LEVEL_M``), so the
    bowl is carved that much deeper; the level and the shore are not moved.

    For each connected water region we compute a single water-surface elevation
    (10th percentile of the region's source-DEM elevations — robust against
    DEM/OSM misalignment that leaves the odd peak inside a lake polygon). The
    Lake Generator prefab in Enfusion later draws the water surface at this
    level. The terrain inside the polygon is lowered with a *linear gradient*
    that runs from 0 at the shore to `region_max_depth` at the deepest
    interior point:

        region_max_depth = min(max_depth_m, max_dist_m × shore_slope_m_per_m)
        depth(pixel)     = region_max_depth × dist_to_shore(pixel) / max_dist

    Pre-v1.3.5 every pixel further than `max_depth_m / shore_slope_m_per_m`
    from any shore hit `max_depth_m` and the whole interior was a flat
    plateau. The new shape ramps continuously across the region, so the bowl
    is visible in the heightmap PNG for any region size, while small ponds
    still stay shallow (their `max_dist_m × slope` cap fires before
    `max_depth_m`). `region_depth_map`, if given, overrides `max_depth_m`
    per labelled region so different water types (lakes/rivers/sea) can be
    carved with different ceilings in a single call.
    """
    water_mask_bool = water_mask.astype(bool, copy=False)
    if keep_mask is not None:
        # #628: ground that is neither levelled nor blended (the carved
        # streams and their banks through and beside a wetland). The bowl
        # starts at its edge, as at a shore.
        keep_mask = np.asarray(keep_mask, dtype=bool)
        water_mask_bool = water_mask_bool & ~keep_mask
        water_mask = water_mask_bool
    if not water_mask_bool.any():
        return elevation

    labeled, n_features = ndimage.label(water_mask_bool)
    if n_features == 0:
        return elevation

    # Everything below works on the *water pixels only*, grouped by label.
    # The obvious `labeled == region_id` per region is an O(regions x N^2)
    # trap: a 4993x4993 Swedish tile with ~360 lakes scanned 9 billion cells
    # per loop and this function took 20 s (issue #185). Sorting the water
    # pixels by label once makes every per-region step touch only that
    # region's own pixels, so the total cost is O(water px).
    flat_idx = np.flatnonzero(labeled)
    labs = labeled.reshape(-1)[flat_idx]
    order = np.argsort(labs, kind="stable")
    flat_idx = flat_idx[order]
    labs = labs[order]
    del order, labeled          # ~130 MB of temporaries at 4993x4993

    region_ids = np.arange(1, n_features + 1)
    starts = np.searchsorted(labs, region_ids, side="left")
    ends = np.searchsorted(labs, region_ids, side="right")

    elev_sorted = elevation.reshape(-1)[flat_idx]

    # Water-surface level per region: 10th percentile of the region's source
    # elevations, robust against DEM/OSM misalignment leaving a peak inside
    # the polygon.
    levels = np.zeros(n_features + 1, dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(starts, ends), start=1):
        if hi > lo:
            levels[i] = np.percentile(elev_sorted[lo:hi], 10)

    del elev_sorted

    # `.copy()` is C-ordered by definition, so `reshape(-1)` on it is a view
    # and these flat writes land in the array. Never reshape-and-assign into
    # an array you did not allocate here: on a non-contiguous one the reshape
    # silently returns a copy and the write goes nowhere.
    water_surface_field = elevation.copy()
    water_surface_field.reshape(-1)[flat_idx] = levels[labs]
    if level_out is not None:
        if level_out.shape != elevation.shape or not level_out.flags.c_contiguous:
            raise ValueError("level_out must be C-ordered and shaped like elevation")
        level_out.reshape(-1)[flat_idx] = levels[labs]

    # Single global EDT, then scale per region by that region's maximum
    # shore distance so every region reaches its full `max_depth_m` at its
    # deepest interior point — small ponds get a shallow bowl, large lakes
    # a deep one, both with a continuous gradient.
    dist_px = parallel_edt(water_mask_bool)
    dist_sorted = dist_px.reshape(-1)[flat_idx]
    del dist_px                 # only the per-water-pixel values are needed

    max_dist = np.zeros(n_features + 1, dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(starts, ends), start=1):
        if hi > lo:
            max_dist[i] = dist_sorted[lo:hi].max()

    region_depth_map = region_depth_map or {}
    ceilings = np.full(n_features + 1, float(max_depth_m), dtype=np.float64)
    for region_id, depth in region_depth_map.items():
        if 1 <= region_id <= n_features:
            ceilings[region_id] = float(depth)

    # Per-region cap: small ponds stay shallow (slope x radius caps depth
    # below max_depth_m), large lakes hit `ceiling` at their deepest point.
    # Either way the depth ramps linearly to that maximum.
    region_max_depth = np.minimum(
        ceilings, max_dist * pixel_size_m * shore_slope_m_per_m,
    )

    # A region with no shore distance at all is left at its source elevation,
    # exactly as the per-region loop did when it hit `max_d_px <= 0`.
    valid = max_dist > 0
    safe_max_dist = np.where(valid, max_dist, 1.0)
    norm = dist_sorted / safe_max_dist[labs]   # 0 at shore, 1 at deepest pt
    carved = levels[labs] - float(surface_drop_m) - region_max_depth[labs] * norm

    result = elevation.copy()
    write = valid[labs]
    result.reshape(-1)[flat_idx[write]] = carved[write]

    # Shore blending: smooth land just outside water toward the water *surface*
    # level — not the carved bed — so the bowl doesn't bleed into the terrain.
    if transition_px > 0:
        dilated = ndimage.binary_dilation(
            water_mask_bool, iterations=transition_px,
        )
        transition_zone = dilated & ~water_mask_bool

        if transition_zone.any():
            blend = parallel_gaussian_filter(
                water_mask.astype(np.float32), sigma=transition_px,
            )
            blend = np.clip(blend, 0, 1)
            water_elev = parallel_gaussian_filter(
                water_surface_field, sigma=transition_px,
            )
            result = np.where(
                transition_zone,
                elevation * (1 - blend) + water_elev * blend,
                result,
            )

    if keep_mask is not None:
        result[keep_mask] = elevation[keep_mask]
    return result


# ---------------------------------------------------------------------------
# Flowing water (#304)
# ---------------------------------------------------------------------------
# A river or stream is not a lake: its surface runs downhill. Every flowing
# line gets its own profile, read from the ground along the line, and the bed
# is carved below that profile, not below one level for a whole connected
# region (which cut a stream network down to the river it joins).

# How far the water level may sit below the ground at the line. A level that
# never rises carries a pit, or the foot of an embankment the stream passes
# through, downstream; the cap lets the level rise again instead, and those
# places are counted (they are where a culvert belongs, #336).
FLOW_MAX_CUT_M = 3.0
# Bank: ground this many pixels beyond the channel's edge slopes down to the
# water level (only lowered, never raised).
FLOW_BANK_PX = 3
# Channel depth below the water level: the old river pass's ceiling and shore
# slope, so a stream keeps the depth it had.
FLOW_MAX_DEPTH_M = 2.0
FLOW_SHORE_SLOPE_M_PER_M = 0.3
# #628: the lines whose channel is STREAM_DEPTH_M deep at its centre.
DEEP_CHANNEL_TYPES = ("stream",)
# Sample spacing along a line, in pixels, and the samples one raster window
# covers.
_FLOW_STEP_PX = 0.5
_FLOW_CHUNK = 400
# #683: a line that leaves standing water over a crest that is only in the
# height data (a dam or a weir OpenStreetMap does not have) is not cut
# through it: from where it leaves the water, as long as the raw ground
# holds the water's level, at most OUTLET_HOLD_MAX_M along the line, and
# only where the ground then falls OUTLET_FALL_M or more under that level
# within the same reach (a weir, not the gentle start of a stream).
OUTLET_HOLD_MAX_M = 12.0
OUTLET_FALL_M = 1.0
# #628: the water of a wet line is drawn through the foot of every step of
# its level (``ease_level_steps``), and the channel is cut below that eased
# surface, at most this far below the stepped level. A higher step keeps
# the rest as a step.
FLOW_EASE_MAX_DROP_M = 1.0

# A river drawn as an area: OSM ``natural=water`` + ``water=river`` (the
# "riverbank" polygon), and the same for canals and streams (#315). Flowing
# water, so it follows the profile of the centre line through it instead of
# being levelled like a lake.
FLOWING_AREA_TYPES = ("river", "canal", "stream", "rapids")
# #569: a river area whose carved level varies by no more than this is water
# standing still (an area with no centre line through it is levelled on one
# level). It gets a Lake Generator, flat at that level; a sloping one does not.
FLAT_AREA_LEVEL_SPREAD_M = 0.3
# #633: such an area's level is at most this percentile of the ground on its
# shore (the pixels just outside it), read away from the flowing lines
# (this many pixels) and the other river areas, and only when the shore
# left has at least FLAT_AREA_SHORE_MIN_PX pixels.
FLAT_AREA_SHORE_PERCENTILE = 20.0
FLAT_AREA_INLET_CLEAR_PX = 5
FLAT_AREA_SHORE_MIN_PX = 8


def flow_band_mask(river_mask: np.ndarray, bank_px: int = FLOW_BANK_PX) -> np.ndarray:
    """The carved flowing lines (``_rasterize_river_mask``) with their
    banks: what ``carve_flowing_water`` shaped round each line."""
    return ndimage.binary_dilation(np.asarray(river_mask, dtype=bool), iterations=bank_px + 1)


def _rasterize_flowing_area_mask(water_features, width, height, bbox, vertices=False) -> np.ndarray:
    """Boolean mask of the river / canal / stream *areas* (polygons only: the
    centre lines share their water_type and must not be drawn here)."""
    areas = {
        "type": "FeatureCollection",
        "features": [
            f for f in (water_features or {}).get("features", []) or []
            if ((f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon"))
            and (f.get("properties") or {}).get("water_type") in FLOWING_AREA_TYPES
        ],
    }
    if not areas["features"]:
        return np.zeros((height, width), dtype=bool)
    return rasterize_features_to_mask(areas, width, height, bbox, vertices=vertices).astype(bool)


def bounded_downhill_levels(
    ground: np.ndarray, max_cut_m: float, start_level: float | None = None,
) -> tuple[np.ndarray, int]:
    """The highest water level along a line that does not rise, never stands
    above the ground, and stays at most ``max_cut_m`` below it.

    ``ground`` is ordered downstream. Where the cut would exceed the cap the
    level rises to ``ground - max_cut_m``: the count of those samples is
    returned with the levels. ``start_level`` ties the first sample to the end
    of the line flowing into it.
    """
    ground = np.asarray(ground, dtype=np.float64)
    levels = np.empty_like(ground)
    capped = 0
    prev = np.inf if start_level is None else float(start_level)
    for i, g in enumerate(ground):
        level = prev if prev < g else g
        if g - level > max_cut_m:
            level = g - max_cut_m
            capped += 1
        levels[i] = level
        prev = level
    return levels, capped


def ease_level_steps(
    level: np.ndarray, along_m: np.ndarray, max_drop_m: float | None = None,
) -> np.ndarray:
    """The water surface along a line whose level falls in steps.

    The carve's level falls in steps (a drop of a decimetre or two, then
    flat for several metres; sometimes a long flat tread and half a metre
    at once). Written as it is, the spline gets point pairs a metre apart
    with the drop between them, and Workbench reports degenerate triangles
    in the river mesh there (red quads across the river). This draws the
    surface through the foot of every step instead: a straight slope from
    each step's foot to the next one's. That is never above the level, so
    the water stays between the banks the carve cut.

    #628: the surface is up to one step below the level at the lip, so the
    channel has to be cut below this surface, not below the level
    (``carve_flowing_water`` does). ``max_drop_m`` bounds how far below the
    level it may go; beyond that the rest of a step stays a step.

    ``level`` is in either direction; a level that rises somewhere (the
    3 m cut cap over a barrier) is eased section by section, each section
    one that only falls. ``along_m``: each sample's distance along the line.
    """
    level = np.asarray(level, dtype=np.float64)
    n = len(level)
    if n < 3:
        return level.copy()
    falling = level[-1] <= level[0]
    v = level if falling else level[::-1]
    a = np.asarray(along_m, dtype=np.float64)
    a = a if falling else (a[-1] - a[::-1])
    d = np.diff(v)
    eased = v.copy()
    # Sections between rises: [start, stop) of samples that only fall.
    cuts = np.concatenate(([0], np.flatnonzero(d > 1e-6) + 1, [n]))
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        if s1 - s0 < 3:
            continue
        seg = v[s0:s1]
        knots = np.unique(np.concatenate(
            ([0], np.flatnonzero(np.diff(seg) < -1e-6) + 1, [s1 - s0 - 1])
        ))
        line = np.interp(a[s0:s1], a[s0:s1][knots], seg[knots])
        eased[s0:s1] = np.minimum(line, seg)
    if max_drop_m is not None:
        eased = np.maximum(eased, v - float(max_drop_m))
    return eased if falling else eased[::-1]


def _densify_px(coords_px: np.ndarray, step: float) -> np.ndarray:
    """Points every ``step`` pixels along a polyline (pixel coordinates)."""
    if len(coords_px) < 2:
        return coords_px.copy()
    seg = np.diff(coords_px, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    out = [coords_px[:1]]
    for p, d, n in zip(coords_px[:-1], seg, seg_len):
        k = max(1, int(np.ceil(n / step)))
        t = (np.arange(1, k + 1) / k)[:, None]
        out.append(p + d * t)
    return np.vstack(out)


def is_intermittent(props: dict) -> bool:
    """A waterway that runs dry part of the year: OSM ``intermittent=yes``,
    and Lantmäteriet's ``persistence`` mapped to the same (#569)."""
    value = (props or {}).get("intermittent", "")
    return value is True or str(value).strip().lower() == "yes"


def _flowing_lines(water_features: dict) -> list[tuple[str, list, dict]]:
    """(water_type, coordinates, info) of every flowing line, merged end to
    end within one water type, so a stream split into several ways is one
    line. ``info["parts"]`` lists the source ways of that type as
    ``(coordinates, name, intermittent)``, for telling which way each part
    of a merged line came from (#569: an intermittent way gets no water).
    The merge itself is unchanged by that: it decides the carve (#304)."""
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge

    by_type: dict[str, list] = {}
    parts_by_type: dict[str, list] = {}
    for feature in water_features.get("features", []) or []:
        props = feature.get("properties", {}) or {}
        water_type = props.get("water_type", "")
        if water_type not in _RIVER_WATER_TYPES or is_covered(props):
            continue
        geom = feature.get("geometry", {}) or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") == "LineString":
            parts = [coords]
        elif geom.get("type") == "MultiLineString":
            parts = coords
        else:
            continue
        name = str(props.get("name") or "")
        intermittent = is_intermittent(props)
        for part in parts:
            if len(part) >= 2:
                line = [(float(c[0]), float(c[1])) for c in part]
                by_type.setdefault(water_type, []).append(line)
                parts_by_type.setdefault(water_type, []).append((line, name, intermittent))

    lines: list[tuple[str, list, dict]] = []
    for water_type, parts in by_type.items():
        info = {"parts": parts_by_type.get(water_type, [])}
        try:
            merged = linemerge(MultiLineString(parts))
            geoms = [merged] if isinstance(merged, LineString) else list(merged.geoms)
            lines.extend(
                (water_type, list(g.coords), info) for g in geoms if len(g.coords) >= 2
            )
        except Exception:
            lines.extend((water_type, p, info) for p in parts)
    return lines


def _named_samples(pts: np.ndarray, parts_px: list) -> np.ndarray:
    """For each sample of a carved line (pixels), whether the source way
    nearest to it has a name."""
    import shapely

    if not parts_px:
        return np.zeros(len(pts), dtype=bool)
    tree = shapely.STRtree([shapely.LineString(c) for c, _n, _i in parts_px])
    nearest = tree.nearest(shapely.points(pts[:, 0], pts[:, 1]))
    return np.array([bool(parts_px[i][1]) for i in nearest], dtype=bool)


def field_stream_samples(
    pts: np.ndarray, field_mask: Optional[np.ndarray], named: np.ndarray, pixel_size_m: float,
) -> np.ndarray:
    """#621: the samples of a stream (pixels, in order) that are a dug
    watercourse between fields: no name, straight, a crop field
    (``field_mask``, the raster's crop cells) on both sides, for
    ``FIELD_STREAM_MIN_RUN_M`` or more (see config/rivers.py)."""
    from config.rivers import (
        FIELD_STREAM_MIN_RUN_M,
        FIELD_STREAM_PROBES_M,
        FIELD_STREAM_STRAIGHT,
        FIELD_STREAM_WINDOW_M,
    )

    n = len(pts)
    out = np.zeros(n, dtype=bool)
    if field_mask is None or n < 3 or not field_mask.any():
        return out
    h, w = field_mask.shape
    t = np.gradient(pts, axis=0)
    ln = np.hypot(t[:, 0], t[:, 1])
    ln[ln == 0] = 1.0
    nx, ny = -t[:, 1] / ln, t[:, 0] / ln
    both = np.ones(n, dtype=bool)
    for sgn in (1.0, -1.0):
        side = np.zeros(n, dtype=bool)
        for d_m in FIELD_STREAM_PROBES_M:
            c = np.rint(pts[:, 0] + sgn * nx * d_m / pixel_size_m).astype(np.intp)
            r = np.rint(pts[:, 1] + sgn * ny * d_m / pixel_size_m).astype(np.intp)
            ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
            side |= ok & field_mask[np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)]
        both &= side
    seg = np.hypot(*np.diff(pts, axis=0).T) * pixel_size_m
    along = np.concatenate(([0.0], np.cumsum(seg)))
    k = max(1, int(round(FIELD_STREAM_WINDOW_M / max(float(np.mean(seg)), 1e-6))))
    i0 = np.clip(np.arange(n) - k, 0, n - 1)
    i1 = np.clip(np.arange(n) + k, 0, n - 1)
    chord = np.hypot(*(pts[i1] - pts[i0]).T) * pixel_size_m
    straight = chord >= FIELD_STREAM_STRAIGHT * np.maximum(along[i1] - along[i0], 1e-6)
    cand = both & straight & ~np.asarray(named, dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], cand.astype(np.int8), [0]))))
    for a, b in zip(edges[::2], edges[1::2]):
        if along[b - 1] - along[a] >= FIELD_STREAM_MIN_RUN_M:
            out[a:b] = True
    return out


def rasterize_crop_fields(
    fields, land_use, width: int, height: int, bbox, transformer=None,
) -> Optional[np.ndarray]:
    """The raster's crop cells (``field_ditches.field_polygons``: the
    parcels, else the blocks, else the mapped farmland), for #621. None
    without any. ``fields`` and ``land_use`` are WGS84 and ``bbox`` the
    raster's bounds in the terrain's CRS: ``transformer`` projects them
    (None: they are in the raster's CRS already)."""
    from services.field_ditches import field_polygons

    feats, _source = field_polygons(fields, land_use)
    if not feats:
        return None
    mask = rasterize_features_to_mask(
        project_features_to_terrain({"type": "FeatureCollection", "features": feats}, transformer),
        width, height, bbox, vertices=True,
    ).astype(bool)
    return mask if mask.any() else None


def _crop_field_mask_step(fields, land_use, shape, bbox, transformer) -> Optional[np.ndarray]:
    """``rasterize_crop_fields`` for the carve; a failure costs the field
    watercourses their own profile only (#621)."""
    try:
        return rasterize_crop_fields(fields, land_use, shape[1], shape[0], bbox, transformer)
    except Exception:  # noqa: BLE001 - every stream is then cut as a forest stream
        logger.warning("Crop fields for the field watercourses were not read", exc_info=True)
        return None


def _attribute_samples(pts: np.ndarray, parts_px: list) -> tuple[np.ndarray, str]:
    """For each sample of a carved line (pixels), whether the source way
    nearest to it is intermittent; and the name most of its samples carry
    ("" when none). ``parts_px``: ``(coords_px, name, intermittent)``."""
    import shapely

    if not parts_px:
        return np.zeros(len(pts), dtype=bool), ""
    geoms = [shapely.LineString(c) for c, _n, _i in parts_px]
    tree = shapely.STRtree(geoms)
    nearest = tree.nearest(shapely.points(pts[:, 0], pts[:, 1]))
    flags = np.array([parts_px[i][2] for i in nearest], dtype=bool)
    names = [parts_px[i][1] for i in nearest if parts_px[i][1]]
    name = max(set(names), key=names.count) if names else ""
    return flags, name


def _carve_flowing_water_step(
    elevation, water_features, bbox, cell_size_m, sea_mask, job, standing_mask=None,
    area_mask=None, profiles_out=None, flat_area_level_out=None, outcome=None,
    field_mask=None, stream_gap_mask=None,
):
    """Run ``carve_flowing_water``; a failure leaves the streams uncarved and
    flags the run, it never fails the job (and never falls back to levelling
    streams per region, which is the bug of #304). A failure also leaves
    ``profiles_out`` empty and ``flat_area_level_out`` untouched, so the
    rivers get no water (#569).

    Ground inside ``standing_mask`` (the lake pass's polygons) is left alone:
    the lake pass re-levels it anyway, and its level is the 10th percentile
    of the ground in the lake, which a channel cut first would drag down."""
    import time

    try:
        started = time.perf_counter()
        profiles: list = []
        flat_level = (
            np.full(elevation.shape, np.nan) if flat_area_level_out is not None else None
        )
        carved, stats = carve_flowing_water(
            elevation, water_features, bbox, cell_size_m, area_mask=area_mask,
            profiles_out=profiles, flat_area_level_out=flat_level, field_mask=field_mask,
            stream_gap_mask=stream_gap_mask, standing_mask=standing_mask,
        )
        if sea_mask is not None and sea_mask.any():
            # The sea was carved to its own profile already (#215).
            carved = np.where(sea_mask.astype(bool), elevation, carved)
        if standing_mask is not None and standing_mask.any():
            carved = np.where(standing_mask.astype(bool), elevation, carved)
        logger.info(
            f"Flowing water: {stats['lines']} line(s), {stats['samples']} samples, "
            f"level capped {FLOW_MAX_CUT_M:.0f} m below the ground at "
            f"{stats['capped']} sample(s), deepest cut {stats['max_cut_m']:.1f} m, "
            f"{stats['areas']} river area(s) ({stats['areas_without_line']} with no "
            f"centre line, levelled on their own ground; {stats.get('areas_flat', 0)} "
            f"flat), {time.perf_counter() - started:.1f} s"
        )
        if profiles_out is not None:
            profiles_out.extend(profiles)
        if outcome is not None:
            outcome["ok"] = True
        if flat_area_level_out is not None and flat_level is not None:
            done = np.isfinite(flat_level)
            if sea_mask is not None and sea_mask.any():
                done &= ~sea_mask.astype(bool)
            flat_area_level_out[done] = flat_level[done]
        if job:
            job.add_log(
                f"Carved {stats['lines']} river and stream bed(s) along the ground"
            )
        return carved
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Carving river and stream beds failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "stream_beds_unavailable")
        if job:
            job.add_log(
                "River and stream beds could not be carved; streams lie on the "
                "ground as it is",
                "warning",
            )
        return elevation


def _tie_mouths(prepared: list, max_cut_m: float, surface_of, area_mask=None) -> int:
    """#626: a wet line that ends on another wet line's course (a tributary
    at a node of the main line) meets that line's water at its level.

    The levels are tied end to start only (a line continuing another); a
    tributary's own level at its mouth is the ground there, usually a
    decimetre or three above the main line's water, and the two waters met
    with a step. Here the tributary's last samples, those that lie in the
    main line's water (its river area and bank ramp, ``area_mask``, or its
    channel),
    are lowered to the main line's surface abreast of each (never raised,
    never rising downstream, never more than ``max_cut_m`` under the
    ground), and its surface is eased again, so it slopes down to the mouth
    over its last tread. Mouths are taken lowest first: a line is tied
    before the lines that end on it.

    ``prepared``: the carve's runs ``[hw_px, depth, pts, ground, water_type,
    info, levels, surface_levels]``, changed in place. Returns the count."""
    from scipy.spatial import cKDTree

    from config.rivers import WET_WATER_TYPES

    wet = [k for k, r in enumerate(prepared) if r[4] in WET_WATER_TYPES and len(r[2]) >= 3]
    if len(wet) < 2:
        return 0
    pts = np.concatenate([prepared[k][2] for k in wet])
    owner = np.concatenate([np.full(len(prepared[k][2]), k) for k in wet])
    local = np.concatenate([np.arange(len(prepared[k][2])) for k in wet])
    tree = cKDTree(pts)
    trees: dict = {}
    tied = 0
    for k in sorted(wet, key=lambda k: float(prepared[k][6][-1])):
        run = prepared[k]
        own, ground, levels = run[2], run[3], run[6]
        end = own[-1]
        best = None
        for q in tree.query_ball_point(end, _MOUTH_TIE_PX):
            o, i = int(owner[q]), int(local[q])
            # Not the line itself, and not another line's end: that is one
            # line continuing another, tied where it starts.
            if o == k or i < _MOUTH_END_PX or i >= len(prepared[o][2]) - _MOUTH_END_PX:
                continue
            d = float(np.hypot(*(pts[q] - end)))
            if best is None or d < best[0]:
                best = (d, o)
        if best is None:
            continue
        main = prepared[best[1]]
        if best[1] not in trees:
            trees[best[1]] = cKDTree(main[2])
        # The tributary's last samples in the main line's water.
        a = max(len(own) - _MOUTH_RUN_PX, 0)
        dist, abreast = trees[best[1]].query(own[a:])
        in_water = dist <= main[0] + 1.0
        if area_mask is not None:
            rc = np.rint(own[a:, ::-1]).astype(np.intp)
            in_water |= area_mask[rc[:, 0], rc[:, 1]]
        in_water[-1] = True
        first = len(in_water) - 1
        while first > 0 and in_water[first - 1]:
            first -= 1
        a += first
        target = np.minimum.accumulate(np.minimum(levels[a:], main[7][abreast[first:]]))
        target = np.maximum(target, ground[a:] - max_cut_m)
        if np.any(target < levels[a:] - 1e-6):
            levels[a:] = np.minimum(levels[a:], target)
            run[7] = surface_of(run)
            tied += 1
    return tied


# A line's end within this many pixels of another line's sample is a mouth
# on that line; that line's first and last _MOUTH_END_PX samples do not count.
_MOUTH_TIE_PX = 1.5
_MOUTH_END_PX = 3
# The tributary's water is tied over at most this many of its last samples
# (half the widest river area the water plan spans, at the carve's step).
_MOUTH_RUN_PX = 100


_SOURCE_CLEAR_PX = 3


def _area_end_stubs(in_area: np.ndarray, near_area: np.ndarray) -> np.ndarray:
    """#682: the samples at either end of a line that lie past its river
    area's outline, each of them within reach of it (``near_area``), where
    the line has been through the area (``in_area``). A line that runs on
    beyond the area, or only ends near one, has none."""
    stub = np.zeros(len(in_area), dtype=bool)
    if not in_area.any():
        return stub
    first = int(np.argmax(in_area))
    last = len(in_area) - 1 - int(np.argmax(in_area[::-1]))
    if first > 0 and near_area[:first].all():
        stub[:first] = True
    if last < len(in_area) - 1 and near_area[last + 1:].all():
        stub[last + 1:] = True
    return stub


def _outlet_crests(pts, source, labels, lake_levels, pixel_size_m):
    """#683: per sample of a line (downstream order, pixels), whether it is
    on a crest the line leaves standing water over, and the water's level
    there; ``(None, None)`` when it has none.

    From each sample where the line leaves a body of ``labels`` (the lake
    pass's cells), the samples whose raw ``source`` ground holds that body's
    level (the lake pass's own: the 10th percentile of its ground), at most
    ``OUTLET_HOLD_MAX_M`` along the line, are the crest, if the ground then
    falls ``OUTLET_FALL_M`` or more under the level within that reach."""
    rows, cols = source.shape
    rc = np.rint(pts[:, ::-1]).astype(np.intp)
    rc[:, 0] = np.clip(rc[:, 0], 0, rows - 1)
    rc[:, 1] = np.clip(rc[:, 1], 0, cols - 1)
    body = labels[rc[:, 0], rc[:, 1]]
    raw = source[rc[:, 0], rc[:, 1]]
    n = len(pts)
    if n < 2 or not body.any():
        return None, None
    along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T)))) * pixel_size_m
    held = np.zeros(n, dtype=bool)
    level_at = np.full(n, np.nan)
    for i in np.flatnonzero((body[:-1] > 0) & (body[1:] == 0)) + 1:
        label = int(body[i - 1])
        if label not in lake_levels:
            lake_levels[label] = float(np.percentile(source[labels == label], 10))
        lake = lake_levels[label]
        reach = (along >= along[i]) & (along <= along[i] + OUTLET_HOLD_MAX_M)
        reach[:i] = False
        stop = i
        while stop < n and reach[stop] and body[stop] == 0 and raw[stop] >= lake:
            stop += 1
        if stop == i:
            continue
        after = reach.copy()
        after[:stop] = False
        if not (after & (raw <= lake - OUTLET_FALL_M)).any():
            continue
        held[i:stop] = True
        level_at[i:stop] = lake
    if not held.any():
        return None, None
    return held, level_at


def _stamped(shape, rr, cc, values) -> np.ndarray:
    """``values`` written at the cells (``rr``, ``cc``) of a zero raster."""
    img = np.zeros(shape)
    img[rr, cc] = values
    return img


def _source_starts(prepared: list, water_features: dict, area_mask, bbox) -> list[bool]:
    """Per carved run, whether it starts from nothing (#620): a stream
    (``DEEP_CHANNEL_TYPES``) whose first sample lies inside the raster, away
    from its edge, from every other flowing line and from every mapped water
    area (a lake it flows out of, a wetland, a river area)."""
    from services.utils.rasterize import rasterize_features_to_mask

    flags = [False] * len(prepared)
    candidates = [
        k for k, run in enumerate(prepared)
        if run[4] in DEEP_CHANNEL_TYPES and len(run[2]) >= 3
    ]
    if not candidates:
        return flags
    height, width = area_mask.shape
    other = np.zeros(area_mask.shape, dtype=np.int32)
    for k, run in enumerate(prepared):
        pts = run[2]
        other[
            np.rint(pts[:, 1]).astype(np.intp), np.rint(pts[:, 0]).astype(np.intp),
        ] = k + 1
    polygons = {
        "type": "FeatureCollection",
        "features": [
            f for f in (water_features.get("features") or [])
            if ((f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon"))
        ],
    }
    water = np.asarray(area_mask, dtype=bool)
    if polygons["features"]:
        water = water | rasterize_features_to_mask(
            polygons, width, height, bbox, vertices=True).astype(bool)
    reach = _SOURCE_CLEAR_PX
    for k in candidates:
        c, r = (int(round(v)) for v in prepared[k][2][0])
        if not (reach <= r < height - reach and reach <= c < width - reach):
            continue
        win = (slice(r - reach, r + reach + 1), slice(c - reach, c + reach + 1))
        near = other[win]
        if np.any((near != 0) & (near != k + 1)) or water[win].any():
            continue
        flags[k] = True
    return flags


def _ground_under_runs(source: np.ndarray, runs: list) -> list:
    """The ground under each run of a flowing line: the lowest across its
    width (a square of ``2 * half width + 1`` cells) at each of its points,
    ``ndimage.minimum_filter(source, size)[rows, cols]``. Read at the points
    of the runs only, all runs of one width together
    (``tiles.minimum_filter_at``): the filter was run over the whole map
    once per width for them, 8 s of a 16 km map. One array per run, in the
    runs' order."""
    from services.utils.tiles import minimum_filter_at

    cells = [np.rint(run[2][:, ::-1]).astype(np.intp) for run in runs]
    ground_of: list = [None] * len(runs)
    for radius in sorted({run[0] for run in runs}):
        members = [i for i, run in enumerate(runs) if run[0] == radius]
        lowest = minimum_filter_at(
            source, 2 * radius + 1,
            np.concatenate([cells[i][:, 0] for i in members]),
            np.concatenate([cells[i][:, 1] for i in members]),
        )
        start = 0
        for i in members:
            ground_of[i] = lowest[start:start + len(cells[i])].copy()
            start += len(cells[i])
    return ground_of


def carve_flowing_water(
    elevation: np.ndarray,
    water_features: dict,
    bbox: tuple[float, float, float, float],
    pixel_size_m: float,
    max_cut_m: float = FLOW_MAX_CUT_M,
    bank_px: int = FLOW_BANK_PX,
    area_mask: np.ndarray | None = None,
    profiles_out: list | None = None,
    flat_area_level_out: np.ndarray | None = None,
    field_mask: np.ndarray | None = None,
    stream_gap_mask: np.ndarray | None = None,
    standing_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Carve every river, stream, canal, ditch and drain along its own profile.

    ``standing_mask`` (#683, the lake pass's cells): a line that leaves such
    water over a crest in the height data (``_outlet_crests``) cuts nothing
    on the crest, and no channel cuts the crest's ground.

    ``stream_gap_mask`` (#622, bool, the raster's shape): a stream's samples
    inside it cut nothing, and no stream cuts the ground inside it. A large
    building on a stream is kept, and the stream is dry under it
    (``building_water.stream_gap_mask``).

    For each line: the ground under it (the lowest pixel within the channel's
    half width, so a line drawn a metre off the real channel still finds it),
    a water level that runs downhill along it (``bounded_downhill_levels``, in
    whichever direction the ground falls), and a channel below that level,
    ``FLOW_MAX_DEPTH_M`` at most, with banks that slope down to it. Ground is
    only ever lowered. Lines are tied where one flows into another.

    River areas (``area_mask``, see ``FLOWING_AREA_TYPES``; rasterised from
    the features when not given) take the level of the nearest centre line
    inside them, so the river's profile is carried across its width (#315),
    and are carved below it from their shore. An area with no centre line in
    it is levelled on its own lowest ground (counted in the stats).

    ``profiles_out`` (#569): when a list, one dict per carved line is
    appended to it, its samples in downstream order: ``water_type``,
    ``name``, ``intermittent`` (per sample: the way it came from is),
    ``half_width_px``, ``px`` (an N x 2 array of column, row in this raster's
    pixels, as the channel was cut: pixel index = array index), ``level``
    (the stepped water level along the line, metres) and ``surface_level``
    (#628: the level the channel was cut below; for a wet type the level
    eased through the foot of every step, ``ease_level_steps``, else the
    level itself). The river water is written from these, so it sits in the
    channel this carve made.

    ``flat_area_level_out`` (#569): when an array of the raster's shape, the
    pixels of every river area carved to one level (within
    ``FLAT_AREA_LEVEL_SPREAD_M``) get that level; the rest are left as they
    are. Such an area is water standing still, and gets a Lake Generator.

    Returns the new elevation and a stats dict.
    """
    from config.rivers import (
        FIELD_STREAM_DEPTH_M,
        FIELD_STREAM_RAMP_M,
        STREAM_BANK_NOISE_SHARE,
        STREAM_BANK_NOISE_WAVE_M,
        STREAM_BED_NOISE_M,
        STREAM_BED_NOISE_WAVE_M,
        STREAM_BANK_SHORTER_PX,
        STREAM_CORE_FULL_PX,
        STREAM_CORE_ZERO_PX,
        STREAM_DEPTH_M,
        STREAM_MEANDER_SHARE,
        STREAM_MEANDER_WAVE_M,
        STREAM_SOURCE_DEPTH_SHARE,
        STREAM_SOURCE_TAPER_M,
        WET_WATER_TYPES,
    )
    from scipy.spatial import cKDTree
    from services.colour_map import value_noise
    from services.feature_extractor import _estimate_river_width

    west, south, east, north = bbox
    height, width = elevation.shape
    # The vertex rule (#684), as ``rasterize.vertex_px``: column ``c`` is the
    # ground at ``west + c * (east - west) / (width - 1)``.
    sx = (width - 1) / (east - west) if width > 1 else 0.0
    sy = (height - 1) / (north - south) if height > 1 else 0.0

    source = np.asarray(elevation, dtype=np.float64)
    result = source.copy()

    # 1. Every line in vertex coordinates, cut to the raster.
    runs = []   # (half_width_px, depth_m, samples Nx2 (col,row), water_type, info)
    for water_type, coords, info in _flowing_lines(water_features):
        width_m = _estimate_river_width(water_type)
        hw_px = max(1, int(round(width_m / (2.0 * pixel_size_m))))
        depth_m = min(FLOW_MAX_DEPTH_M, hw_px * pixel_size_m * FLOW_SHORE_SLOPE_M_PER_M)
        if water_type in DEEP_CHANNEL_TYPES:
            depth_m = STREAM_DEPTH_M
        px = np.array([((x - west) * sx, (north - y) * sy) for x, y in coords])
        pts = _densify_px(px, _FLOW_STEP_PX)
        inside = (
            (pts[:, 0] >= 0) & (pts[:, 0] <= width - 1)
            & (pts[:, 1] >= 0) & (pts[:, 1] <= height - 1)
        )
        # Contiguous runs inside the raster.
        edges = np.flatnonzero(np.diff(np.concatenate(([0], inside.astype(np.int8), [0]))))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 2:
                runs.append((hw_px, depth_m, pts[a:b], water_type, info))

    if area_mask is None:
        area_mask = _rasterize_flowing_area_mask(water_features, width, height, bbox, vertices=True)
    area_mask = np.asarray(area_mask, dtype=bool)

    stats = {
        "lines": len(runs), "samples": 0, "capped": 0, "max_cut_m": 0.0,
        "areas": 0, "areas_without_line": 0, "mouths_tied": 0,
    }
    if not runs and not area_mask.any():
        return result, stats

    # 2. Ground and orientation per run.
    ground_of = _ground_under_runs(source, runs)
    prepared = []
    for (hw_px, depth_m, pts, water_type, info), ground in zip(runs, ground_of):
        down, _ = bounded_downhill_levels(ground, max_cut_m)
        up, _ = bounded_downhill_levels(ground[::-1], max_cut_m)
        if np.sum(ground - down) > np.sum(ground[::-1] - up):
            pts, ground = pts[::-1], ground[::-1]
        prepared.append([hw_px, depth_m, pts, ground, water_type, info])

    # #683: the crests the lines leave standing water over. Their samples
    # take the water's level (so the level does not start at the foot of
    # the weir) and cut nothing, and their ground is kept from every channel.
    held_by_run: dict[int, np.ndarray] = {}   # by id() of the run's samples
    crest_keep = None
    if standing_mask is not None and np.shape(standing_mask) == source.shape:
        standing = np.asarray(standing_mask, dtype=bool)
        if standing.any():
            labels, _n = ndimage.label(standing)
            lake_levels: dict[int, float] = {}
            for run in prepared:
                hw_px, _d, pts, ground = run[:4]
                held, lake_lv = _outlet_crests(
                    pts, source, labels, lake_levels, pixel_size_m,
                )
                if held is None:
                    continue
                held_by_run[id(pts)] = held
                run[3] = np.where(held, np.minimum(np.maximum(ground, lake_lv), source[
                    np.rint(pts[:, 1]).astype(np.intp), np.rint(pts[:, 0]).astype(np.intp)]),
                    ground)
                if crest_keep is None:
                    crest_keep = np.zeros(source.shape, dtype=bool)
                rc = np.rint(pts[held][:, ::-1]).astype(np.intp)
                # The channel's and its banks' reach: the crest is kept from
                # the lake's samples' banks and the foot's alike.
                r = int(hw_px) + int(bank_px) + 1
                for dr in range(-r, r + 1):
                    for dc in range(-r, r + 1):
                        if dr * dr + dc * dc > r * r:
                            continue
                        rr = np.clip(rc[:, 0] + dr, 0, source.shape[0] - 1)
                        cc = np.clip(rc[:, 1] + dc, 0, source.shape[1] - 1)
                        crest_keep[rr, cc] |= source[rr, cc] >= lake_lv[held]
                stats["outlet_crests"] = stats.get("outlet_crests", 0) + 1

    # 3. Levels, upstream lines first, each tied to the lines ending where
    # it starts.
    prepared.sort(key=lambda r: -float(r[3][0]))
    end_levels: dict[tuple[int, int], float] = {}

    def _key(p):
        return (int(round(p[0])), int(round(p[1])))

    for run in prepared:
        hw_px, depth_m, pts, ground = run[:4]
        start = end_levels.get(_key(pts[0]))
        levels, capped = bounded_downhill_levels(ground, max_cut_m, start_level=start)
        run.append(levels)
        k = _key(pts[-1])
        end_levels[k] = min(end_levels.get(k, np.inf), float(levels[-1]))
        stats["samples"] += len(levels)
        stats["capped"] += capped

    def _surface(run):
        # #628: a wet line's channel is cut below the surface its water is
        # written at (the level eased through the foot of each step), so
        # the water is as deep on the tread above a drop as below it.
        pts, levels = run[2], run[6]
        if run[4] in WET_WATER_TYPES and len(levels) >= 3:
            along = np.concatenate(([0.0], np.cumsum(
                np.hypot(*np.diff(pts, axis=0).T)))) * pixel_size_m
            return ease_level_steps(levels, along, FLOW_EASE_MAX_DROP_M)
        return levels

    for run in prepared:
        run.append(_surface(run))
    # A river area's water reaches its bank ramp, just outside the area.
    stats["mouths_tied"] = _tie_mouths(
        prepared, max_cut_m, _surface,
        ndimage.binary_dilation(area_mask, iterations=bank_px + 2) if area_mask.any() else None,
    )
    for run in prepared:
        if len(run[6]):
            stats["max_cut_m"] = max(stats["max_cut_m"], float(np.max(run[3] - run[7])))
    sources = _source_starts(prepared, water_features, area_mask, bbox)
    stats["sources"] = int(sum(sources))
    stats["field_stream_km"] = 0.0

    # 4. Raster: the channel and its banks, window by window.
    line_level = np.full(source.shape, np.inf) if area_mask.any() else None
    # The distance out from a river area is only asked "within this line's
    # half width?": worked out in tiles to one cell past the widest line, it
    # answers that as the whole-map transform does (services.utils.tiles).
    area_dist = None
    if line_level is not None:
        from services.utils.tiles import edt_tiles

        area_dist = np.empty(source.shape, dtype=np.float64)

        def _keep_area_dist(rows, cols, dist):
            area_dist[rows, cols] = dist

        widest = max((float(run[0]) for run in prepared), default=0.0)
        edt_tiles(area_mask, widest + 1.0, _keep_area_dist, invert=True)
    parts_px_by_type: dict[str, list] = {}
    for (hw_px, depth_m, pts, ground, water_type, info, levels, surface_levels), is_source in zip(
        prepared, sources,
    ):
        if water_type not in parts_px_by_type:
            parts_px_by_type[water_type] = [
                (
                    np.array([((x - west) * sx, (north - y) * sy)
                              for x, y in coords]),
                    name, intermittent,
                )
                for coords, name, intermittent in info.get("parts", [])
            ]
        n_pts = len(pts)
        stream = water_type in DEEP_CHANNEL_TYPES
        seg_m = np.hypot(*np.diff(pts, axis=0).T) * pixel_size_m
        along_m = np.concatenate(([0.0], np.cumsum(seg_m)))
        # #621: where the stream is a dug watercourse between fields, its
        # channel is one cell wide and as deep as every stream was.
        in_field = (
            field_stream_samples(
                pts, field_mask, _named_samples(pts, parts_px_by_type[water_type]), pixel_size_m,
            ) if stream and field_mask is not None else np.zeros(n_pts, dtype=bool)
        )
        stats["field_stream_km"] = stats.get("field_stream_km", 0.0) + float(
            seg_m[in_field[:-1]].sum()) / 1000.0
        depths = np.where(in_field, min(FIELD_STREAM_DEPTH_M, float(depth_m)), float(depth_m))
        hws = np.where(in_field, 0.0, float(hw_px))
        banks = np.full(n_pts, float(bank_px))
        # Owner 2026-12-20: a small stream's channel by the true distance to
        # its line (see config.rivers.STREAM_CORE_FULL_PX), its bank shorter.
        narrow = (~in_field).astype(np.float64) if stream else np.zeros(n_pts)
        if stream:
            banks = np.where(
                in_field, banks, float(max(bank_px - STREAM_BANK_SHORTER_PX, 1)),
            )
        lean = np.zeros(n_pts)
        if stream:
            if in_field.any():
                # From one depth to the other over FIELD_STREAM_RAMP_M.
                k = max(1, int(round(FIELD_STREAM_RAMP_M / max(float(np.mean(seg_m)), 1e-6))) | 1)
                depths = ndimage.uniform_filter1d(depths, size=k, mode="nearest")
            # #620: pools and shallows in the bed, banks of uneven length,
            # and the deep side wandering from bank to bank. Seeded on the raster's own
            # metres: the same map carves the same stream.
            xm, zm = pts[:, 0] * pixel_size_m, pts[:, 1] * pixel_size_m
            wild = ~in_field
            depths = depths + wild * STREAM_BED_NOISE_M * 0.5 * value_noise(
                xm, zm, STREAM_BED_NOISE_WAVE_M, 620)
            banks = banks * (1.0 + STREAM_BANK_NOISE_SHARE * value_noise(
                xm, zm, STREAM_BANK_NOISE_WAVE_M, 621))
            lean = wild * STREAM_MEANDER_SHARE * value_noise(xm, zm, STREAM_MEANDER_WAVE_M, 622)
        # #620: a stream that starts from nothing grows into its channel.
        if is_source:
            depths = depths * np.clip(
                STREAM_SOURCE_DEPTH_SHARE
                + (1.0 - STREAM_SOURCE_DEPTH_SHARE) * along_m / STREAM_SOURCE_TAPER_M,
                0.0, 1.0,
            )
        tang = np.gradient(pts, axis=0) if n_pts >= 2 else np.zeros((n_pts, 2))
        if profiles_out is not None:
            flags, name = _attribute_samples(pts, parts_px_by_type[water_type])
            profiles_out.append({
                "water_type": water_type,
                "name": name,
                "intermittent": flags,
                "half_width_px": int(hw_px),
                "px": np.asarray(pts, dtype=np.float64),
                "level": np.asarray(levels, dtype=np.float64),
                "surface_level": np.asarray(surface_levels, dtype=np.float64),
                "source": bool(is_source),
                "field": in_field.copy(),
            })
        reach = hw_px + int(math.ceil(float(banks.max()))) + 2
        # #633: inside a river area the area's own carve cuts the bed, shore
        # to shore (step 5). The line's channel has one width for its type
        # (a river's 15 m); through an area narrower than that it cut the
        # shore away on both sides, and the area's water stood over the
        # sunken bank. So the line's samples inside an area cut nothing.
        rr_all = np.rint(pts[:, 1]).astype(np.intp)
        cc_all = np.rint(pts[:, 0]).astype(np.intp)
        cuts = ~area_mask[rr_all, cc_all] if line_level is not None else np.ones(len(pts), bool)
        if line_level is not None:
            # #682: nor does a stub of it past the area's outline, within
            # the channel's half width of it: the river's full channel cut
            # there is a pit beside the area (1.9 m on SE_59N_15E).
            cuts &= ~_area_end_stubs(
                ~cuts, area_dist[rr_all, cc_all] <= hw_px,
            )
        held = held_by_run.get(id(pts))
        if held is not None:
            cuts = cuts & ~held
        if stream and stream_gap_mask is not None:
            # #622: no channel through a large building and round it. The
            # samples there cut nothing at all: a stream that skirts the
            # building just inside the gap leaves no half bank outside it.
            in_gap = stream_gap_mask[rr_all, cc_all]
            cuts = cuts & ~in_gap
            stats["building_gap_samples"] = stats.get("building_gap_samples", 0) + int(in_gap.sum())
        for c0 in range(0, len(pts), _FLOW_CHUNK):
            c_pts = pts[c0:c0 + _FLOW_CHUNK][cuts[c0:c0 + _FLOW_CHUNK]]
            c_lv = surface_levels[c0:c0 + _FLOW_CHUNK][cuts[c0:c0 + _FLOW_CHUNK]]
            c_dp = depths[c0:c0 + _FLOW_CHUNK][cuts[c0:c0 + _FLOW_CHUNK]]
            c_per = [
                v[c0:c0 + _FLOW_CHUNK][cuts[c0:c0 + _FLOW_CHUNK]]
                for v in (hws, banks, lean, tang[:, 0], tang[:, 1], narrow)
            ]
            if not len(c_pts):
                continue
            r0 = max(0, int(np.floor(c_pts[:, 1].min())) - reach)
            r1 = min(height, int(np.ceil(c_pts[:, 1].max())) + reach + 1)
            q0 = max(0, int(np.floor(c_pts[:, 0].min())) - reach)
            q1 = min(width, int(np.ceil(c_pts[:, 0].max())) + reach + 1)
            level_img = np.full((r1 - r0, q1 - q0), np.inf)
            rr = np.rint(c_pts[:, 1]).astype(np.intp) - r0
            cc = np.rint(c_pts[:, 0]).astype(np.intp) - q0
            np.minimum.at(level_img, (rr, cc), c_lv)
            depth_img = np.zeros(level_img.shape)
            np.maximum.at(depth_img, (rr, cc), c_dp)
            centre = np.isfinite(level_img)
            dist, (ir, ic) = ndimage.distance_transform_edt(~centre, return_indices=True)
            surface = level_img[ir, ic]
            depth_here = depth_img[ir, ic]
            # The sample's own half width, bank length, lean and direction,
            # read at the nearest centre cell as the depth is.
            hw_here, bank_here, lean_here, tx_here, ty_here, narrow_here = (
                _stamped(level_img.shape, rr, cc, v)[ir, ic] for v in c_per
            )
            win_src = source[r0:r1, q0:q1]
            win_out = result[r0:r1, q0:q1]

            in_channel = dist <= hw_here
            norm = np.clip(1.0 - dist / (hw_here + 1.0), 0.0, 1.0)
            # Which side of the line the cell is on (0 on the line).
            gr, gc = np.indices(level_img.shape)
            side = np.sign(tx_here * (gr - ir) - ty_here * (gc - ic))
            norm = norm * (1.0 + lean_here * side)
            target = np.where(in_channel, surface - depth_here * norm, np.inf)

            in_bank = (dist > hw_here) & (dist <= hw_here + bank_here)
            t = (dist - hw_here) / np.maximum(bank_here, 1e-6)
            bank = surface + (win_src - surface) * t
            target = np.where(in_bank, bank, target)
            if (narrow_here > 0.5).any():
                # A small stream (owner 2026-12-20): the depth by the true
                # distance to the line, so where the line runs between two
                # vertices both are cut, and a diagonal stream has water over
                # its whole length on the terrain's split cells.
                dt, _ = cKDTree(c_pts).query(
                    np.column_stack(((gc + q0).ravel(), (gr + r0).ravel())))
                dt = dt.reshape(level_img.shape)
                # #620's meander: the deep side's core reaches further out
                # (never less far on the other side, which would dam a
                # diagonal stream).
                zero = STREAM_CORE_ZERO_PX * (1.0 + np.maximum(lean_here * side, 0.0))
                core = np.clip(
                    (zero - dt) / (zero - STREAM_CORE_FULL_PX), 0.0, 1.0,
                )
                t_n = (dt - zero) / np.maximum(bank_here, 1e-6)
                target_n = np.where(
                    dt <= zero, surface - depth_here * core,
                    np.where(t_n <= 1.0, surface + (win_src - surface) * t_n, np.inf),
                )
                target = np.where(narrow_here > 0.5, target_n, target)
            if stream and stream_gap_mask is not None:
                # #622: nor the bank of a sample outside it.
                target = np.where(stream_gap_mask[r0:r1, q0:q1], np.inf, target)
            if crest_keep is not None:
                # #683: nor a weir's crest the water leaves a lake over.
                target = np.where(crest_keep[r0:r1, q0:q1], np.inf, target)

            np.minimum(win_out, target, out=win_out)

        if line_level is not None:
            # The area is carved below the surface the water is written at
            # (#628), as the channel is.
            np.minimum.at(line_level, (rr_all, cc_all), surface_levels)

    # 5. River areas: the centre line's level carried across the width.
    if area_mask.any():
        _carve_flowing_areas(
            source, result, area_mask, line_level, pixel_size_m, bank_px, stats,
            flat_level_out=flat_area_level_out,
        )

    return result, stats


def _carve_flowing_areas(
    source, result, area_mask, line_level, pixel_size_m, bank_px, stats, flat_level_out=None,
):
    """Carve each river area below the level of the centre line through it.

    Each pixel takes the level of the nearest centre-line sample inside the
    area (a level that falls downstream along the river), and the bed
    deepens from the shore at ``FLOW_SHORE_SLOPE_M_PER_M`` down to
    ``FLOW_MAX_DEPTH_M``. Banks slope down to the level over ``bank_px``.
    Writes into ``result`` (only ever lowering it). An area carved to one
    level (``FLAT_AREA_LEVEL_SPREAD_M``) writes it into ``flat_level_out``
    when that is given, and is counted in ``stats["areas_flat"]`` (#569)."""
    height, width = source.shape
    labels, n = ndimage.label(area_mask)
    stats["areas"] = int(n)
    stats.setdefault("areas_flat", 0)
    if n == 0:
        return
    reach = bank_px + 2
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        r0 = max(0, sl[0].start - reach)
        r1 = min(height, sl[0].stop + reach)
        c0 = max(0, sl[1].start - reach)
        c1 = min(width, sl[1].stop + reach)
        own = labels[r0:r1, c0:c1] == i
        src = source[r0:r1, c0:c1]
        out = result[r0:r1, c0:c1]

        levels_here = (
            np.where(own, line_level[r0:r1, c0:c1], np.inf)
            if line_level is not None else np.full(own.shape, np.inf)
        )
        centre = np.isfinite(levels_here)
        if centre.any():
            _, (ir, ic) = ndimage.distance_transform_edt(~centre, return_indices=True)
            level = levels_here[ir, ic]
        else:
            # No centre line through it: it cannot be told which way it
            # flows, so it gets one level, its own low ground.
            stats["areas_without_line"] += 1
            level = np.full(own.shape, float(np.percentile(src[own], 10)))

        outside = ndimage.distance_transform_edt(~own)
        own_levels = level[own]
        flat = bool(
            own_levels.size
            and float(own_levels.max() - own_levels.min()) <= FLAT_AREA_LEVEL_SPREAD_M
        )
        if flat:
            # #633: water standing still is held by its shore. The level
            # came from the line through the area; where the land round the
            # area lies lower than that, the Lake Generator's sheet stood
            # up to a metre above the grass. The shore away from the
            # flowing lines and the other river areas (the inlet and the
            # outlet) caps it.
            rim = (~own) & (outside <= 1.5)
            if line_level is not None:
                # Where a line enters or leaves: its pixels outside the area
                # (not the line through it, which in a narrow area runs
                # within a few pixels of the whole shore).
                near = ndimage.binary_dilation(
                    np.isfinite(line_level[r0:r1, c0:c1]) & ~own,
                    iterations=FLAT_AREA_INLET_CLEAR_PX,
                )
                rim &= ~near
            rim &= ~ndimage.binary_dilation(area_mask[r0:r1, c0:c1] & ~own, iterations=2)
            if int(rim.sum()) >= FLAT_AREA_SHORE_MIN_PX:
                cap = float(np.percentile(src[rim], FLAT_AREA_SHORE_PERCENTILE))
                if cap < float(np.median(own_levels)):
                    stats["areas_level_capped"] = stats.get("areas_level_capped", 0) + 1
                level = np.minimum(level, cap)
                own_levels = level[own]

        shore = ndimage.distance_transform_edt(own) * pixel_size_m
        depth = np.minimum(FLOW_MAX_DEPTH_M, shore * FLOW_SHORE_SLOPE_M_PER_M)
        if flat:
            # #903: its Lake Generator's water is written below the level,
            # as a lake's is, and the bed lies that much deeper.
            depth = depth + LAKE_SURFACE_BELOW_LEVEL_M
        target = np.where(own, level - depth, np.inf)

        in_bank = (~own) & (outside <= bank_px)
        bank = level + (src - level) * (outside / float(bank_px))
        target = np.where(in_bank, bank, target)
        np.minimum(out, target, out=out)

        if flat:
            stats["areas_flat"] += 1
            if flat_level_out is not None:
                view = flat_level_out[r0:r1, c0:c1]
                view[own] = float(np.median(own_levels))


# ---------------------------------------------------------------------------
# Export functions
# ---------------------------------------------------------------------------

def save_heightmap_png(heightmap: np.ndarray, output_path: str) -> str:
    """Save a 16-bit heightmap as PNG."""
    # The 16-bit mode is derived from the array dtype, never passed as `mode=`:
    # Pillow removes that parameter in 13, and it reinterpreted the raw buffer
    # rather than converting, so a dtype drift would have silently emitted a
    # garbage heightmap. A C-contiguous uint16 array maps to an "I;16" image,
    # which Pillow writes as a 16-bit greyscale PNG - the format Enfusion's
    # terrain importer expects.
    heightmap = np.ascontiguousarray(heightmap, dtype=np.uint16)
    img = Image.fromarray(heightmap)
    img.save(output_path)
    logger.info(f"Saved heightmap PNG: {output_path} ({heightmap.shape[1]}x{heightmap.shape[0]})")
    return output_path


def save_heightmap_preview(heightmap: np.ndarray, output_path: str) -> str:
    """Save an 8-bit grayscale preview of the heightmap."""
    try:
        preview = (heightmap.astype(np.float32) / 256).astype(np.uint8)
        img = Image.fromarray(preview)  # uint8 -> "L", no `mode=` (Pillow 13)
        img.save(output_path)
        logger.info(f"Saved heightmap preview: {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to save heightmap preview to {output_path}: {e}", exc_info=True)
        raise


def save_heightmap_asc(
    heightmap: np.ndarray,
    output_path: str,
    cellsize: float = 2.0,
    xllcorner: float = 0.0,
    yllcorner: float = 0.0,
    nodata_value: int = -9999,
    height_scale: float = 1.0,
    height_offset: float = 0.0,
) -> str:
    """
    Save heightmap as ESRI ASCII Grid (.asc) for Enfusion import.

    The ASC contains real elevation values (not 16-bit normalised).
    """
    nrows, ncols = heightmap.shape
    real_elevation = heightmap.astype(np.float32) * height_scale + height_offset

    with open(output_path, "w") as f:
        f.write(f"ncols         {ncols}\n")
        f.write(f"nrows         {nrows}\n")
        f.write(f"xllcorner     {xllcorner}\n")
        f.write(f"yllcorner     {yllcorner}\n")
        f.write(f"cellsize      {cellsize}\n")
        f.write(f"NODATA_value  {nodata_value}\n")
        # Vectorized export: numpy formats the entire grid in C, ~10-50× faster
        # than the Python row loop it replaces.
        np.savetxt(f, real_elevation, fmt="%.3f", delimiter=" ")

    logger.info(f"Saved heightmap ASC: {output_path} ({ncols}x{nrows})")
    return output_path


def save_metadata(metadata: dict, output_path: str) -> str:
    """Save terrain metadata as JSON."""
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    return output_path


# ---------------------------------------------------------------------------
# Main heightmap pipeline (composite)
# ---------------------------------------------------------------------------

# How many times the road bed is laid again around buildings it would
# undermine. The first round finds nearly all of them; a later one only the
# few whose neighbour's kept ground stopped the bed half way across theirs.
_ROAD_BED_BUILDING_ROUNDS = 4


def _has_ditches(roads) -> bool:
    from config.roads import ROAD_DITCH_PROP

    return any(
        (feature.get("properties") or {}).get(ROAD_DITCH_PROP)
        for feature in (roads or {}).get("features") or []
    )


def _without_ditches(roads) -> dict:
    from config.roads import ROAD_DITCH_PROP

    return {
        **roads,
        "features": [
            {**feature, "properties": {**(feature.get("properties") or {}), ROAD_DITCH_PROP: False}}
            for feature in roads.get("features") or []
        ],
    }


def _no_ditch_mask(land_mask, buildings, transformer, shape, cell_size_m):
    """Where no ditch is cut (#332): the urban land and bare rock of
    ``land_mask``, and the ground within ``ROAD_DITCH_BUILDING_CLEAR_M`` of a
    building. ``None`` when that is nowhere."""
    from config.roads import ROAD_DITCH_BUILDING_CLEAR_M

    mask = None
    if land_mask is not None and land_mask.shape == shape and land_mask.any():
        mask = land_mask.astype(bool)
    if buildings:
        from services.building_pads import building_ground_masks

        masks = building_ground_masks(buildings, transformer, shape, cell_size_m)
        if masks is not None:
            clear_px = max(1, math.ceil(ROAD_DITCH_BUILDING_CLEAR_M / cell_size_m))
            near = ndimage.binary_dilation(masks[1], iterations=clear_px)
            mask = near if mask is None else (mask | near)
    return mask


def _no_ditch_land_mask(road_features_wgs84, land_use_features, transformer, metadata, shape):
    """Urban land and the mountain (bare rock, scree, fell) on the terrain
    raster, where no ditch is cut (#332, #391). ``None`` when no road may have a ditch, or no such land is
    mapped. Never fails the step: without it the buildings still keep ditches
    out of town."""
    from config.roads import ROAD_DITCH_NO_LAND_USE

    if not land_use_features or not land_use_features.get("features"):
        return None
    if not _has_ditches(road_features_wgs84):
        return None
    try:
        bbox = terrain_raster_bounds(metadata, transformer)
        if not bbox:
            return None
        mask = rasterize_features_to_mask(
            project_features_to_terrain(land_use_features, transformer),
            shape[1], shape[0], bbox,
            filter_tags={"type": list(ROAD_DITCH_NO_LAND_USE)}, vertices=True,
        ).astype(bool)
    except Exception:  # noqa: BLE001 - the buildings still keep ditches out of town
        logger.warning("Urban land could not be rasterised for the ditches", exc_info=True)
        return None
    logger.info(
        f"Ditches: {int(mask.sum())} vertices of urban land or bare rock get none"
    )
    return mask if mask.any() else None


def _lay_road_bed(
    elevation, roads, transformer, cell_size_m, water_mask_union, buildings, no_ditch,
    open_mask=None, bridges=None, field_ditches=None, fords=None,
):
    """The bed, laid again around the buildings it would harm. Returns
    ``(bedded, stats)`` as ``build_road_bed`` does. ``open_mask``: the water
    the bed is laid over all the same (the stream crossings, #336).
    ``field_ditches``: the lines of the ditches between fields (#488)."""
    from services.road_bed import BedRelay, build_road_bed

    # Only ``building_masks`` differs between the lays below: what a lay
    # works out without reading the buildings is handed on (BedRelay).
    relay = BedRelay()
    bedded, stats = build_road_bed(
        elevation, roads, transformer, cell_size_m,
        protect_mask=water_mask_union, no_ditch_mask=no_ditch,
        open_mask=open_mask, bridges=bridges, field_ditches=field_ditches, fords=fords,
        relay=relay,
    )
    # A building keeps the ground it stands on (#309's promise). Most have
    # foundation to spare and are left to the bed; the ones it would
    # undermine, and the ones that need their plot levelled, get their ground
    # back by laying the bed again around them. Keeping one building's ground
    # can leave the bed half way across its neighbour's (an annexe inside the
    # house's apron), so the bed is checked again until it harms none; the
    # kept set only grows.
    kept_buildings = 0
    if stats is not None and buildings:
        from services.building_pads import (
            NaturalSeats, building_ground_masks, buildings_needing_their_ground,
        )

        theirs: list = []
        seen: set[int] = set()
        # The natural terrain is the same every round, and a building that
        # keeps its ground is not asked about again.
        seats = NaturalSeats(elevation)
        for _ in range(_ROAD_BED_BUILDING_ROUNDS):
            more = [
                building for building in buildings_needing_their_ground(
                    elevation, bedded, buildings, transformer, cell_size_m,
                    seats=seats, skip=seen,
                )
                if id(building) not in seen
            ]
            if not more:
                break
            theirs.extend(more)
            seen.update(id(building) for building in more)
            masks = building_ground_masks(
                theirs, transformer, elevation.shape, cell_size_m,
            )
            if masks is None:
                break
            del bedded
            bedded, stats = build_road_bed(
                elevation, roads, transformer, cell_size_m,
                protect_mask=water_mask_union, building_masks=masks,
                no_ditch_mask=no_ditch, open_mask=open_mask, bridges=bridges,
                field_ditches=field_ditches, fords=fords, relay=relay,
            )
            kept_buildings = len(theirs)
            if stats is None:
                break
    if stats is not None:
        stats["buildings_kept_their_ground"] = kept_buildings
    return bedded, stats


def _crossing_blocked(
    water_features, bbox, cell_size_m, lake_mask, wetland_mask, sea_mask, river_area_mask,
):
    """The water a road over a small stream is never laid across (#336):
    lakes, wetlands, the sea, rivers and canals (a bridge or a ford, even
    beside a stream crossing), and river areas wider than a brook
    (``stream_crossings.wide_parts``). Projected ``water_features``, as the
    masks."""
    from services.stream_crossings import CROSSING_WATER_TYPES, wide_parts

    rows, cols = lake_mask.shape
    blocked = (
        lake_mask.astype(bool) | wetland_mask.astype(bool) | sea_mask.astype(bool)
        | _rasterize_river_mask(
            water_features, cols, rows, bbox, cell_size_m,
            water_types=tuple(t for t in _RIVER_WATER_TYPES if t not in CROSSING_WATER_TYPES),
            vertices=True,
        ).astype(bool)
    )
    if river_area_mask is not None and river_area_mask.any():
        blocked |= wide_parts(river_area_mask, cell_size_m)
    return blocked


def _narrow_large_mouths_step(elevation, crossings, profiles, transformer, blocked, job):
    """#664: ``culverts.narrow_large_mouths`` on the finished ground. On a
    failure the ground is left as it was and the run is flagged: the pipes
    and the water then find the mouths themselves, at a bed as wide as it
    was carved."""
    try:
        from services.culverts import narrow_large_mouths

        out = np.array(elevation, copy=True)
        stats = narrow_large_mouths(
            out, crossings, profiles, transformer.terrain_size_m, keep=blocked,
        )
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Narrowing the stream beds at the large culverts failed", exc_info=True)
        for c in crossings:
            c.pop("large_mouths", None)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "culvert_mouths_not_narrowed")
        return elevation
    if stats["chains"]:
        logger.info(
            f"Large culverts: {stats['chains']} chain(s) end at the foot of the slope; the "
            f"bed narrows to {stats['mouths']} open mouth(s) ({stats['raised_cells']} "
            f"vertices raised, at most {stats['max_raise_m']:.2f} m; "
            f"{stats.get('no_own_line', 0)} mouth(s) with no line of their own)"
        )
    return out


def _stream_crossings_step(
    road_features_wgs84, water_features_wgs84, transformer, shape, cell_size_m,
    water_mask_union, blocked, job, rail_features=None, bridges=None,
):
    """Find where roads cross small streams (#336) and the water the road
    bed is laid over there. Returns ``(crossings, open_mask)``; on a failure
    ``([], None)`` and the run is flagged: the roads then dip into the streams
    as before, and no pipe is laid, but the job goes on."""
    if transformer is None or water_mask_union is None or not water_features_wgs84:
        return [], None
    try:
        from services.road_processor import classify_road_features
        from services.stream_crossings import crossing_open_mask, find_stream_crossings

        roads = (
            classify_road_features(road_features_wgs84, None, "")
            if road_features_wgs84 else {"type": "FeatureCollection", "features": []}
        )
        if rail_features and rail_features.get("features"):
            # The railway beds too (#355): they run on over small streams.
            roads = {
                "type": "FeatureCollection",
                "features": list(roads.get("features") or []) + list(rail_features["features"]),
            }
        crossings = find_stream_crossings(
            roads, water_features_wgs84, transformer, blocked=blocked,
            cell_size_m=cell_size_m,
        )
        if bridges:
            # #375: no pipe chain under a deck; the deck passes over.
            from services.road_bridges import drop_crossings_under

            crossings, under = drop_crossings_under(crossings, bridges)
            if under:
                logger.info(f"Stream crossings: {under} under a bridge deck get no culvert")
        open_mask = crossing_open_mask(
            crossings, shape, transformer, water_mask_union, blocked=blocked,
        )
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Finding road and stream crossings failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "stream_culverts_unavailable")
        if job:
            job.add_log(
                "Road and stream crossings could not be found; roads dip into "
                "the streams they cross and no culverts are laid",
                "warning",
            )
        return [], None
    if crossings:
        logger.info(
            f"Stream crossings: {len(crossings)} road(s) over a ditch, drain or "
            f"stream ({sum(1 for c in crossings if c['covered'])} tagged as "
            f"under ground); the road bed is laid across them"
        )
    return crossings, open_mask


def _plan_bridges_step(road_features_wgs84, transformer, job, water_features_wgs84=None):
    """Where the decks over the bridge ways go (#375,
    ``road_bridges.plan_bridges``). ``([], {})`` on a failure, which is
    flagged: the bridge roads then dip into what they cross, as before.
    ``water_features_wgs84`` (#625): the pillars keep out of that water."""
    if transformer is None or not road_features_wgs84:
        return [], {}
    try:
        from services.road_bridges import plan_bridges
        from services.road_processor import classify_road_features

        roads = classify_road_features(road_features_wgs84, None, "")
        plans, stats = plan_bridges(roads, transformer, water_features_wgs84)
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Planning the bridge decks failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "road_bridges_unavailable")
        if job:
            job.add_log(
                "The bridge decks could not be planned; roads on bridges dip "
                "into what they cross",
                "warning",
            )
        return [], {}
    if stats.get("ways"):
        logger.info(
            f"Bridges: {stats['ways']} bridge way(s) -> {stats['decks']} deck(s) of "
            f"{stats['spans']} span(s), {stats['shared']} way(s) sharing a deck, "
            f"{stats['off_terrain']} off the terrain, {stats['too_curved']} bending too sharply "
            f"for straight spans, {stats.get('unconnected', 0)} that no way meets at either end, "
            f"{stats.get('footpaths', 0)} path, footway, steps or bridleway bridge(s) left without one, "
            f"{stats.get('twins_merged', 0)} twin way(s) on one wide deck with its twin, "
            f"{stats.get('twins_parted', 0)} twin pair(s) pushed apart, "
            f"{stats.get('pairs_in_step', 0)} pair(s) over water laid in step"
        )
    return plans, stats


def _path_fords_step(roads, water_features_wgs84, transformer, bridges, blocked, job):
    """#668: where a path goes through a small stream
    (``path_fords.find_path_fords``), for the bed to shape. ``None`` without
    water features (a caller that passes none: the bed is laid as before
    #668) and on a failure, which is flagged: the paths then cross as the
    ground is and a path bridge keeps its prefab's road flatter."""
    if water_features_wgs84 is None or transformer is None:
        return None
    try:
        from services.path_fords import find_path_fords

        return find_path_fords(roads, water_features_wgs84, transformer, bridges, blocked)
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Finding the path fords failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "path_fords_unavailable")
        return None


def _road_bed_step(
    elevation, road_features_wgs84, transformer, cell_size_m, water_mask_union, job,
    buildings=None, no_ditch_land=None, open_mask=None, rail_features=None, bridges=None,
    field_ditches=None, field_out: Optional[dict] = None,
    water_features_wgs84=None, crossing_blocked=None,
):
    """Step 5a of ``generate_heightmap``: the road bed (#317), with ditches
    beside rural roads on Nordic maps (#332), and between crop fields (#488).

    ``field_ditches`` are the lines of the field ditches
    (``field_ditches.plan_field_ditches``); the cells cut for them come back
    in ``field_out["mask"]`` (``None`` without). A failure in them costs them
    alone: the bed is laid again without and the run flagged
    ``field_ditches_unavailable``.

    Returns ``(elevation, stats, flat, street_flat, ditch, entrances)``: the
    terrain, the bed's numbers for the metadata (``None`` when no bed was
    made), boolean rasters of the cells that now carry a road's height (every
    road / streets only) and of the cells a ditch was cut into, ``None``
    without a bed (``ditch``: without a ditch), and the field and forest
    entrances across the ditches, where culverts may go (#334; empty without
    a ditch). ``rail_features`` (``railways.bed_features``, #355) are laid in
    the same call, above every road; their numbers and rasters come back in
    ``stats["rail"]``. Like every step it must not take the
    job down with it: on a failure the terrain is returned as it came and the
    run is flagged. A failure in the ditches alone costs only the ditches.

    #668: with ``water_features_wgs84`` the fords are shaped where a path
    goes through a small stream (``path_fords``; not where
    ``crossing_blocked``), and their records come back in
    ``field_out["fords"]`` (``None`` when the fords could not be found: the
    paths then cross as before #668 and the run is flagged
    ``path_fords_unavailable``).
    """
    from services.road_processor import classify_road_features

    rails = list((rail_features or {}).get("features") or [])
    if road_features_wgs84 is None:
        road_features_wgs84 = {"type": "FeatureCollection", "features": []}
    logger.info("Levelling the ground under roads...")
    if job:
        job.add_log(
            f"Levelling the ground under "
            f"{len(road_features_wgs84['features'])} roads"
            + (f" and {len(rails)} railway pieces" if rails else "")
            + "..."
        )

    def _with_rails(collection):
        if not rails:
            return collection
        return {**collection, "features": list(collection.get("features") or []) + rails}

    try:
        # A no-op for the pipeline, whose roads arrive classified; a caller
        # with raw OSM ways gets the default classification.
        roads = classify_road_features(road_features_wgs84, None, "")
        fords = _path_fords_step(
            roads, water_features_wgs84, transformer, bridges, crossing_blocked, job,
        )
        try:
            no_ditch = (
                _no_ditch_mask(no_ditch_land, buildings, transformer, elevation.shape, cell_size_m)
                if _has_ditches(roads) or field_ditches else None
            )
            try:
                bedded, stats = _lay_road_bed(
                    elevation, _with_rails(roads), transformer, cell_size_m, water_mask_union,
                    buildings, no_ditch, open_mask, bridges, field_ditches, fords,
                )
            except Exception:  # noqa: BLE001 - the field ditches must not cost the rest
                if not field_ditches:
                    raise
                logger.warning("Cutting ditches between fields failed", exc_info=True)
                from services.degraded_run import mark as _mark_degraded

                _mark_degraded(job, "field_ditches_unavailable")
                field_ditches = None
                bedded, stats = _lay_road_bed(
                    elevation, _with_rails(roads), transformer, cell_size_m, water_mask_union,
                    buildings, no_ditch, open_mask, bridges, None, fords,
                )
        except Exception:  # noqa: BLE001 - the ditches must not cost the bed
            if not _has_ditches(roads):
                raise
            logger.warning("Cutting ditches beside roads failed", exc_info=True)
            from services.degraded_run import mark as _mark_degraded

            _mark_degraded(job, "road_ditches_unavailable")
            bedded, stats = _lay_road_bed(
                elevation, _with_rails(_without_ditches(roads)), transformer, cell_size_m,
                water_mask_union, buildings, None, open_mask, bridges, None, fords,
            )
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Levelling the ground under roads failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "road_bed_unavailable")
        if job:
            job.add_log(
                "The ground under roads could not be levelled; "
                "roads may lie below the ground beside them",
                "warning",
            )
        return elevation, None, None, None, None, []
    if stats is None:
        return elevation, None, None, None, None, []
    flat = stats.pop("flat")
    street_flat = stats.pop("street_flat")
    ditch = stats.pop("ditch", None)
    entrances = stats.pop("entrances", [])
    field_mask = stats.pop("field_ditch", None)
    if field_out is not None:
        field_out["mask"] = field_mask
    ford_stats = stats.get("fords")
    if ford_stats is not None:
        # #668: where the roads layer puts spline points through a ford.
        records = ford_stats.pop("records", [])
        if field_out is not None:
            field_out["fords"] = records
        if ford_stats["crossings"]:
            logger.info(
                f"Path fords: {ford_stats['shaped']} of {ford_stats['crossings']} path "
                f"crossing(s) of a small stream shaped as a ford "
                f"({ford_stats['bridge_ways']} on a way tagged as a bridge), "
                f"{ford_stats['over_limit']} too deep for one, "
                f"{ford_stats['no_channel']} with no carved bed; deepest cut "
                f"{ford_stats['max_cut_m']:.2f} m, longest ramp {ford_stats['max_ramp_m']:.1f} m"
            )
    logger.info(
        f"Road bed: {stats['roads']} roads joined at "
        f"{stats['junctions_joined']} junctions, {stats['structures_skipped']} "
        f"bridge/tunnel way(s) left out, {stats['cells_changed']} vertices "
        f"moved ({stats['share_of_terrain'] * 100:.1f}% of the terrain), "
        f"largest cut {stats['max_cut_m']:.2f} m, largest fill "
        f"{stats['max_fill_m']:.2f} m; centre lines moved "
        f"{stats['centreline_p99_change_m']:.2f} m at the 99th percentile, "
        f"{stats['centreline_max_change_m']:.2f} m at most; "
        f"{stats['buildings_kept_their_ground']} building(s) kept their ground; "
        f"{stats['ditch_roads']} road(s) may have a ditch, "
        f"{stats['ditch_cells']} vertices cut as ditch"
    )
    rail = stats.get("rail")
    if rail is not None:
        logger.info(
            f"Railway bed: {rail['pieces']} piece(s), {rail['km']:.1f} km; "
            f"{rail['level_crossings_joined']} level crossing(s) joined to the "
            f"road; {rail['cells_changed']} vertices moved, largest cut "
            f"{rail['max_cut_m']:.2f} m, largest fill {rail['max_fill_m']:.2f} m; "
            f"steepest grade {rail['max_grade'] * 100:.1f}% "
            f"(99th percentile {rail['p99_grade'] * 100:.1f}%)"
        )
        if job:
            job.add_log(
                f"Laid a track bed along {rail['km']:.1f} km of railway "
                f"(largest cut {rail['max_cut_m']:.1f} m, largest fill "
                f"{rail['max_fill_m']:.1f} m, {rail['level_crossings_joined']} "
                f"level crossing(s))"
            )
    if job:
        job.add_log(
            f"Levelled the ground under {stats['roads']} roads "
            f"({stats['share_of_terrain'] * 100:.1f}% of the terrain, largest "
            f"cut {stats['max_cut_m']:.1f} m, largest fill "
            f"{stats['max_fill_m']:.1f} m)"
        )
        if stats["ditch_cells"]:
            job.add_log(
                f"Cut ditches beside {stats['ditch_roads']} rural roads "
                f"({stats['ditch_cells'] * cell_size_m * cell_size_m / 10000:.1f} ha)"
            )
        if stats.get("field_ditch_cells"):
            job.add_log(
                f"Cut ditches between crop fields "
                f"({stats['field_ditch_cells'] * cell_size_m * cell_size_m / 10000:.1f} ha)"
            )
    return bedded, stats, flat, street_flat, ditch, entrances


def _raise_dams_step(
    elevation, dam_features, transformer, metadata, cell_size_m,
    lake_level, flat_area_level, river_profiles, job,
):
    """Step 5' of ``generate_heightmap``: the dams as embankments (#605).
    Returns ``services.dams.raise_dams``' result with the new raster under
    ``elevation``, or ``None`` when there is no dam on the raster or the step
    failed (the water then runs through where the dam is, as before)."""
    if not (dam_features or {}).get("features"):
        return None
    if (
        transformer is None
        or not metadata.get("warped_to_terrain")
        or not getattr(transformer, "terrain_size_m", None)
    ):
        return None
    try:
        from services.dams import raise_dams

        levels = None
        for raster in (lake_level, flat_area_level):
            if raster is None:
                continue
            levels = raster.copy() if levels is None else np.where(
                np.isfinite(raster), raster, levels,
            )
        raised, result = raise_dams(
            elevation, dam_features, transformer, cell_size_m,
            levels=levels, river_profiles=river_profiles,
        )
    except Exception:  # noqa: BLE001 - the map is built without the dams
        logger.warning("The dams could not be raised", exc_info=True)
        if job:
            job.add_log("Dams could not be raised; the water runs through them", "warning")
        return None
    if result is None:
        return None
    if job:
        stats = result["stats"]
        job.add_log(
            f"Raised {stats['raised']} dam(s) as embankments "
            f"(up to {stats['max_fill_m']:.1f} m of fill)",
            "info",
        )
    result["elevation"] = raised
    return result


def _earthworks(dam_result, rim_result):
    """The cells the dams (#605) and the lake banks (#646) raised, for the
    surface masks (earthworks: no slope rock, no water paint); None without
    either."""
    out = None
    for result in (dam_result, rim_result):
        if result is None or result.get("reshaped") is None:
            continue
        out = result["reshaped"] if out is None else (out | result["reshaped"])
    return out


def _bank_objects_mask(buildings, road_features, rail_features, transformer, shape, cell_size_m):
    """#646: the cells a building (with its pad), a road or a railway bed
    stands on, which the slope of a lake's bank is not laid over. ``None``
    when there is none or no terrain transformer."""
    if transformer is None:
        return None
    mask = None
    if buildings:
        from services.building_pads import building_ground_masks

        masks = building_ground_masks(buildings, transformer, shape, cell_size_m)
        if masks is not None:
            mask = masks[1].copy()
    from services.road_bed import _built_width_m, _draw, _rail_width_m, half_width_px, road_pixel_lines
    from services.road_processor import classify_road_features

    if road_features and road_features.get("features"):
        # As the crossings step does: the width comes with the class.
        road_features = classify_road_features(road_features, None, "")

    def width_px(feature):
        width = _rail_width_m(feature)
        if width is None:
            width = _built_width_m(feature)
        return None if width is None else 2 * half_width_px(width, cell_size_m) + 1

    for features in (road_features, rail_features):
        if not features or not features.get("features"):
            continue
        lines = road_pixel_lines(features, transformer, shape)
        if lines:
            drawn = _draw(shape, lines, width_px)
            mask = drawn if mask is None else (mask | drawn)
    return mask


def _hold_lake_rims_step(
    elevation, lake_level, flat_area_level, river_profiles, cell_size_m,
    sea_mask, dam_crest, sloping_area_mask, job,
    buildings=None, road_features=None, rail_features=None, transformer=None,
):
    """Step 5'+ of ``generate_heightmap`` (#646): the ground round standing
    water is raised where it does not hold the water
    (``services.lake_rims.hold_standing_water``). Returns its result with
    the new raster under ``elevation``, or ``None`` when nothing was raised
    or the step failed (the sheet then ends in the air there, as before)."""
    if lake_level is None and flat_area_level is None:
        return None
    try:
        from services.lake_rims import hold_standing_water, standing_levels

        keep = None
        for mask in (sea_mask, dam_crest):
            if mask is not None and np.shape(mask) == elevation.shape:
                mask = np.asarray(mask, dtype=bool)
                keep = mask if keep is None else (keep | mask)
        try:
            objects = _bank_objects_mask(
                buildings, road_features, rail_features, transformer,
                elevation.shape, cell_size_m,
            )
        except Exception:  # noqa: BLE001 - the bank is laid without it
            logger.warning("What stands by the lakes could not be drawn", exc_info=True)
            objects = None
        raised, result = hold_standing_water(
            elevation, standing_levels(lake_level, flat_area_level), cell_size_m,
            river_profiles=river_profiles, keep=keep, sloping_area_mask=sloping_area_mask,
            objects=objects,
        )
    except Exception:  # noqa: BLE001 - the map is built without the banks
        logger.warning("The shores of the lakes could not be checked", exc_info=True)
        return None
    if result is None:
        return None
    stats = result["stats"]
    if job and stats["cells"]:
        job.add_log(
            f"Raised the shore of the lakes where it did not hold the water "
            f"({stats['cells']} cells, up to {stats['max_fill_m']:.1f} m)",
            "info",
        )
    result["elevation"] = raised
    return result


def _stream_gap_step(building_features, transformer, metadata, shape, cell_size_m):
    """#622: where the streams are left dry for a large building
    (``building_water.stream_gap_mask``); ``None`` without one, off the
    terrain raster, or on a failure (the streams are then carved as ever)."""
    buildings = (building_features or {}).get("buildings")
    if not buildings or transformer is None or not metadata.get("warped_to_terrain"):
        return None
    try:
        from services.building_water import stream_gap_mask

        return stream_gap_mask(buildings, transformer, shape, cell_size_m)
    except Exception:  # noqa: BLE001 - a step may not fail the job
        logger.warning("Streams under large buildings not left dry", exc_info=True)
        return None


def _skip_buildings_on_roads_step(building_features, road_features, transformer, metadata, job):
    """Step 5''+ of ``generate_heightmap`` (#726): skip the buildings whose
    prefab's box covers more of a built road's centre line than the mapped
    footprint does (``building_roads.skip_buildings_on_roads``). Returns
    the counts, ``None`` when the test did not run."""
    buildings = (building_features or {}).get("buildings")
    if not buildings or not road_features or transformer is None or not metadata.get("warped_to_terrain"):
        return None
    try:
        from services.building_roads import skip_buildings_on_roads

        # The roads as this function holds them: in the terrain's CRS.
        stats = skip_buildings_on_roads(buildings, road_features, transformer, projected=True)
    except Exception:  # noqa: BLE001 - a step may not fail the job
        logger.warning("Buildings not checked against the roads", exc_info=True)
        return None
    summary = building_features.setdefault("stats", {})
    summary["on_roads"] = stats
    if stats["dropped"]:
        summary["total"] = len(buildings)
        by_type: dict = {}
        for building in buildings:
            kind = building.get("building_type")
            by_type[kind] = by_type.get(kind, 0) + 1
        summary["by_type"] = by_type
        if job:
            job.add_log(
                f"Buildings: skipped {stats['dropped']} whose prefab would stand on a "
                f"built road (the prefab's box is larger than the mapped footprint)"
            )
    return stats


def _skip_wet_buildings_step(
    elevation, building_features, transformer, metadata, cell_size_m,
    water_features, lake_level, river_area_level, river_profiles,
    sea_mask, sloping_area_mask, stream_gap, job, dam_features=None,
):
    """Step 5'' of ``generate_heightmap`` (#622): skip the buildings with
    more than 5 % of their placed box on ground below the water, and put
    back the neighbours the overlap pass dropped for them
    (``building_water.skip_wet_buildings``). The flowing water is planned
    here as it will be for the layer (``plan_river_water``), on the
    heightmap as it stands. Returns the counts, ``None`` when the test did
    not run. The overlap pass's eviction list is used up either way."""
    evicted = (building_features or {}).pop("overlap_evicted", None)
    buildings = (building_features or {}).get("buildings")
    if not buildings or transformer is None or not metadata.get("warped_to_terrain"):
        return None
    try:
        from services.building_water import WrittenWater, local_dams, skip_wet_buildings
        from services.river_water import plan_river_water

        stretches, _ = plan_river_water(
            river_profiles, elevation, transformer.terrain_size_m,
            lake_level=lake_level, river_area_level=river_area_level,
            sea_mask=sea_mask, sloping_area_mask=sloping_area_mask,
            building_gap_mask=stream_gap,
        )
        water = WrittenWater(
            elevation, transformer, cell_size_m, water_features=water_features,
            lake_level=lake_level, river_area_level=river_area_level,
            stretches=stretches,
        )
        stats = skip_wet_buildings(
            buildings, water, transformer, evicted=evicted,
            dams=local_dams(dam_features, transformer),
        )
    except Exception:  # noqa: BLE001 - a step may not fail the job
        logger.warning("Buildings not checked against water", exc_info=True)
        return None
    summary = building_features.setdefault("stats", {})
    summary["in_water"] = stats
    if stats["dropped"]:
        summary["total"] = len(buildings)
        by_type: dict = {}
        for building in buildings:
            kind = building.get("building_type")
            by_type[kind] = by_type.get(kind, 0) + 1
        summary["by_type"] = by_type
        if job:
            job.add_log(
                f"Buildings: skipped {stats['dropped']} whose prefab would stand in "
                f"water (more than {stats['max_share']:.0%} of it below a lake, a "
                f"river or a stream)"
                + (f"; {stats['readmitted']} neighbour(s) put back" if stats["readmitted"] else "")
            )
    return stats


# #722: how far out from a kept road the pads read their true distance to it
# (beyond, the distance to the nearest kept vertex is close enough: the bank
# it allows is two metres there and more).
_PAD_ROAD_REACH_CELLS = 4


def _built_roads_mask(road_features, shape, bbox, cell_size_m: float):
    """``_built_roads_reach``'s mask alone."""
    return _built_roads_reach(road_features, shape, bbox, cell_size_m)[0]


def _within_of(line: np.ndarray, reach_m: float, cell_m: float) -> np.ndarray:
    """The cells within ``reach_m`` of a True cell of ``line``: the same as
    ``distance_transform_edt(~line) * cell_m <= reach_m``, worked out tile by tile.

    #739: one transform over a whole 32 km map took a minute or two per road
    width, and the building pads ask for it a few dozen times. A cell's
    nearest line cell within the reach lies within the reach, so a tile with
    a margin of the reach round it gives that cell the same distance; a tile
    with no line cell in its margin has none near and costs nothing. The
    tiles run side by side (services.utils.tiles.edt_tiles)."""
    from services.utils.tiles import edt_tiles

    near = np.zeros(line.shape, dtype=bool)
    if not line.any():
        return near

    def mark(rows, cols, dist):
        near[rows, cols] = dist * cell_m <= reach_m

    # One cell past the reach: "within" includes the reach itself, and the
    # tiles are exact below what they are asked for.
    edt_tiles(line, reach_m / cell_m + 1.0, mark, invert=True)
    return near


def _built_roads_reach(road_features, shape, bbox, cell_size_m: float, reach_m: float = 0.0):
    """``(mask, distance)``. The mask: the roads a building pad never rewrites (#712, owner 2026-12-20):
    every way built as a road on the ground (not a bridge or a tunnel),
    tracks, service ways, driveways and paths too, over its whole built
    width and ``BUILDING_PAD_ROAD_MARGIN_M`` more each side, so no edge of
    the road meets a pad's wall (a 4.5 m service way on a band of +-2 m
    sat 1-2.5 m below the plot beside it). ``None`` with no such road.

    The distance (#722), with ``reach_m``: per vertex, metres from that
    strip (0 on it), measured from the true lines, out to ``reach_m``
    beyond it; ``inf`` further out. ``None`` without ``reach_m``. The pads'
    withdrawal and bank read it (``building_pads.level_building_pads``'s
    ``road_distance``)."""
    from config.buildings import BUILDING_PAD_ROAD_DEFAULT_WIDTH_M, BUILDING_PAD_ROAD_MARGIN_M

    features = (road_features or {}).get("features") or []

    def on_ground(f):
        p = f.get("properties") or {}
        return all(str(p.get(k) or "no").lower() in ("no", "false", "0")
                   for k in ("bridge", "tunnel"))

    def half_width(f):
        p = f.get("properties") or {}
        for key in ("built_width_m", "inferred_width_m"):
            try:
                value = float(p.get(key) or 0.0)
            except (TypeError, ValueError):
                value = 0.0
            if value > 0.0:
                return value / 2.0
        return BUILDING_PAD_ROAD_DEFAULT_WIDTH_M / 2.0

    groups: dict[float, list] = {}
    for f in features:
        if on_ground(f):
            radius = round((half_width(f) + BUILDING_PAD_ROAD_MARGIN_M) * 4.0) / 4.0
            groups.setdefault(radius, []).append(f)
    from PIL import Image, ImageDraw

    west, south, east, north = bbox
    if east <= west or north <= south:
        return None, None
    height, width = shape
    sx = (width - 1) / (east - west)
    sz = (height - 1) / (north - south)

    def draw(members) -> np.ndarray:
        # On the vertex grid itself (vertex i at i, as sample_surface reads
        # it), not `rasterize_features_to_mask`'s [0, width] pixels, which
        # sit up to a vertex east of the line across a map.
        image = Image.new("1", (width, height), 0)
        pen = ImageDraw.Draw(image)
        for f in members:
            geometry = f.get("geometry") or {}
            parts = geometry.get("coordinates") or []
            if geometry.get("type") == "LineString":
                parts = [parts]
            elif geometry.get("type") != "MultiLineString":
                continue
            for part in parts:
                points = [((p[0] - west) * sx, (north - p[1]) * sz) for p in part]
                if len(points) >= 2:
                    pen.line(points, fill=1, width=1)
                elif points:
                    pen.point(points, fill=1)
        return np.array(image, dtype=bool)

    def stations(members) -> np.ndarray:
        # Every way's line on the vertex grid, in metres (vertex i at
        # i * cell_size_m), a point every half metre: the distance to the
        # nearest is the distance to the line to within a centimetre.
        out = []
        for f in members:
            geometry = f.get("geometry") or {}
            parts = geometry.get("coordinates") or []
            if geometry.get("type") == "LineString":
                parts = [parts]
            elif geometry.get("type") != "MultiLineString":
                continue
            for part in parts:
                xy = np.array([((p[0] - west) * sx, (north - p[1]) * sz) for p in part],
                              dtype=np.float64) * cell_size_m
                if len(xy) == 1:
                    out.append(xy)
                for a, b in zip(xy[:-1], xy[1:]):
                    n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / 0.5)))
                    out.append(a + (b - a) * np.linspace(0.0, 1.0, n + 1)[:, None])
        return np.concatenate(out) if out else np.zeros((0, 2))

    from scipy.spatial import cKDTree

    from services.utils.tiles import true_cells

    mask = np.zeros(shape, dtype=bool)
    # Half precision: within a few cm out to 8 m, at 2 bytes a vertex.
    gap = np.full(shape, np.inf, dtype=np.float16) if reach_m > 0.0 else None
    for radius, members in groups.items():
        line = draw(members)
        if not line.any():
            continue
        # PIL puts a line on the pixel its coordinate truncates to, up to a
        # vertex west and north of the way (#722: a road's east edge was
        # left to a pad, 0.87 m above it). The drawn line only finds the
        # vertices near the way; each is kept by its true distance.
        bound = radius + max(reach_m, 0.0)
        near = _within_of(line, bound + 2.0 * cell_size_m, cell_size_m)
        rr, cc = true_cells(near)
        del near, line
        points = stations(members)
        if not rr.size or not len(points):
            continue
        dist, _ = cKDTree(points).query(
            np.column_stack([cc, rr]) * cell_size_m, distance_upper_bound=bound + 1e-6, workers=-1,
        )
        hit = np.isfinite(dist)
        rr, cc, dist = rr[hit], cc[hit], dist[hit]
        mask[rr[dist <= radius + 1e-6], cc[dist <= radius + 1e-6]] = True
        if gap is not None:
            np.minimum.at(gap, (rr, cc), np.maximum(dist - radius, 0.0).astype(np.float16))
    if not mask.any():
        return None, None
    return mask, gap


def _seat_buildings_step(
    elevation, buildings, transformer, metadata, cell_size_m,
    road_features, road_mask, water_mask_union, job,
    street_bed=None, before_bed=None,
):
    """Step 5b of ``generate_heightmap``: level the ground under buildings
    that need it. Returns ``(elevation, stats)``; ``stats`` is ``None`` when
    the step did not run.

    The step can only run on the warped terrain raster (it needs every
    building's place on it), and like every step it must not take the job
    down with it. A run without it must not ship the object pack's houses
    either: they are modelled for a level plot and show daylight on almost
    any other ground. So when the step does not run, or fails, every pack
    building with less foundation than the base game's choice gets that
    prefab back, and the run is flagged.
    """
    from services.building_pads import revert_object_pack, seat_buildings

    if transformer is not None and metadata.get("warped_to_terrain"):
        try:
            # Water keeps its shape. The water step also blends the shore for
            # a few cells outside its mask (`transition_px=3`), and that bank
            # belongs to the water too: read as natural ground it looks like
            # a slope under every waterside building.
            banks = None
            if water_mask_union is not None and water_mask_union.any():
                banks = ndimage.binary_dilation(water_mask_union, iterations=4)
            # Every built road keeps its profile (#712, owner 2026-12-20:
            # tracks, service ways, driveways and paths too; a pad that lifted
            # a track with its plot left a metre's step where it met the
            # street). Not `road_mask`: that is the corridor the road step
            # smoothed, 10 m wide for every way down to a footpath, 30 % of a
            # town. Each way over its built width and half a metre more.
            streets = gap = None
            if road_mask is not None and road_mask.any():
                pad_bbox = terrain_raster_bounds(metadata, transformer)
                if pad_bbox:
                    # #722: and how far each vertex near one is from it, for
                    # the pads' withdrawal and bank.
                    streets, gap = _built_roads_reach(
                        road_features, elevation.shape, pad_bbox, cell_size_m,
                        reach_m=_PAD_ROAD_REACH_CELLS * cell_size_m,
                    )
            # And the bed a street was just given (#317), which reaches as
            # far as the street that will be built: a pad cut into it would
            # put the ground back above the road's edge.
            if street_bed is not None and street_bed.any():
                streets = street_bed if streets is None else (streets | street_bed)
            # The swaps `seat_buildings` makes are kept only if it finishes:
            # it works on copies until then.
            trial = [dict(building) for building in buildings]
            seated, pad_stats = seat_buildings(
                elevation, trial, transformer, cell_size_m,
                protect_mask=banks, road_mask=streets, baseline=before_bed,
                road_distance=gap,
            )
        except Exception:  # noqa: BLE001 - a failed step must not fail the job
            logger.warning("Levelling the ground under buildings failed", exc_info=True)
            if job:
                job.add_log(
                    "The ground under buildings could not be levelled; "
                    "the heightmap is left as it was",
                    "warning",
                )
        else:
            for building, result in zip(buildings, trial):
                building.clear()
                building.update(result)
            if job and pad_stats["levelled"]:
                job.add_log(
                    f"Levelled the ground under {pad_stats['levelled']} of "
                    f"{pad_stats['considered']} buildings (largest cut "
                    f"{pad_stats['max_cut_m']:.1f} m, largest fill "
                    f"{pad_stats['max_fill_m']:.1f} m)"
                )
            if job and pad_stats.get("fell_back"):
                job.add_log(
                    f"{pad_stats['fell_back']} plot(s) could not be levelled for "
                    "the object pack's house and got the base game's building"
                )
            if job and pad_stats["still_open"]:
                job.add_log(
                    f"{pad_stats['still_open']} building(s) still stand over "
                    "ground lower than their foundation reaches",
                    "warning",
                )
            return seated, pad_stats

    reverted = revert_object_pack(buildings)
    if reverted:
        from services.degraded_run import mark as _mark_degraded

        logger.warning(
            f"Plots were not levelled: {reverted} object-pack building(s) "
            "replaced by base-game buildings"
        )
        _mark_degraded(job, "building_pads_unavailable")
    return elevation, None


def _field_ditch_plan_step(fields, land_use, roads, rails, transformer, job) -> Optional[dict]:
    """Where the ditches between crop fields go (#488,
    ``field_ditches.plan_field_ditches``). ``None`` when there are none, or
    when planning them failed: that is logged and flagged
    ``field_ditches_unavailable``, and the rest of the step goes on."""
    try:
        from services.field_ditches import plan_field_ditches

        plan = plan_field_ditches(fields, land_use, roads, rails, transformer)
    except Exception:  # noqa: BLE001 - the field ditches must not cost the heightmap
        logger.warning("Planning the ditches between fields failed", exc_info=True)
        from services.degraded_run import mark as _mark_degraded

        _mark_degraded(job, "field_ditches_unavailable")
        return None
    if plan is None:
        return None
    st = plan["stats"]
    logger.info(
        f"Field ditches: {st['fields']} field(s) ({st['source']}), "
        f"{st['shared_km']:.1f} km shared boundary; {st['km']:.1f} km in "
        f"{st['lines']} line(s) after {st['dropped_along_roads_m']:.0f} m along roads were "
        f"left to the road ditches; {st['crossings']} road crossing(s)"
    )
    return plan if plan["lines"] else None


def _field_ditch_results(plan, mask, bed_stats, transformer, cell_size_m, job):
    """``(lines, crossings)`` of the field ditches as cut (#488), and their
    numbers into ``bed_stats["field_ditches"]``. A crossing keeps its pipes
    only where the ditch was really cut on both sides of the road (water, a
    building or town can take it away)."""
    lines = list(plan["lines"])
    crossings = []
    size = getattr(transformer, "terrain_size_m", None)
    if mask is not None and mask.any() and size:
        from config.roads import ROAD_BED_SHOULDER_M, ROAD_CULVERT_MOUTH_OUT_M

        rows, cols = mask.shape
        width_m, depth_m = size
        near = ndimage.binary_dilation(mask, iterations=1)
        for c in plan["crossings"]:
            wx, wz = c["water_dir"]
            sin = max(math.sin(math.radians(c["angle_deg"])), 1e-3)
            out = (c["road_half_m"] + ROAD_BED_SHOULDER_M) / sin + ROAD_CULVERT_MOUTH_OUT_M + 1.0
            ok = True
            for sign in (-1.0, 1.0):
                x, z = c["x"] + sign * wx * out, c["z"] + sign * wz * out
                col = int(round(x / width_m * (cols - 1)))
                row = int(round((rows - 1) - z / depth_m * (rows - 1)))
                if not (0 <= row < rows and 0 <= col < cols) or not near[row, col]:
                    ok = False
            if ok:
                crossings.append(c)
    st = dict(plan["stats"])
    st["cells"] = int(bed_stats.get("field_ditch_cells", 0))
    st["ha"] = round(st["cells"] * cell_size_m * cell_size_m / 10000.0, 2)
    st["crossings_with_ditch_both_sides"] = len(crossings)
    bed_stats["field_ditches"] = st
    return lines, crossings


def generate_heightmap(
    dem_bytes: bytes,
    road_features: Optional[dict] = None,
    water_features: Optional[dict] = None,
    target_size: int | tuple[int, int] = 4096,
    target_resolution_m: float = 2.0,
    output_dir: Optional[Path] = None,
    job = None,
    transformer=None,
    building_features: Optional[dict] = None,
    land_use_features: Optional[dict] = None,
    rail_features: Optional[dict] = None,
    field_features: Optional[dict] = None,
    field_ditches: bool = False,
    dam_features: Optional[dict] = None,
    level_objects: Optional[dict] = None,
) -> dict:
    """
    Main heightmap generation pipeline.

    Args:
        dem_bytes: Raw GeoTIFF DEM data
        road_features: GeoJSON roads for flattening
        water_features: GeoJSON water bodies for leveling
        target_size: Output heightmap dimensions (pixels).
            - int: square heightmap (size x size)
            - tuple (size_x, size_z): non-square heightmap (width x height)
        target_resolution_m: Target resolution in metres
        output_dir: Directory for output files
        job: Optional MapGenerationJob for logging
        building_features: ``extract_building_features`` result. With a
            transformer, the ground is levelled under each building whose
            foundation is too shallow for its plot (issue #309).
        land_use_features: land-use polygons (WGS84). No ditch is cut in
            urban land or on bare rock (issue #332).
        rail_features: the railway pieces that get a bed
            (``railways.bed_features``, WGS84, #355). Laid with the road bed
            on the warped terrain raster; ``None`` or empty changes nothing.
        field_features: Jordbruksverket's fields (#394, WGS84), for the
            ditches between crop fields (#488).
        field_ditches: cut those ditches (the map's country has ditches,
            ``FIELD_DITCH_COUNTRIES``). They are cut with the road bed, so
            only where there is one.
        dam_features: OSM dams (#605, WGS84), raised as embankments across
            the carved water (``services.dams``). Needs the transformer.
        level_objects: ``{"landmarks", "object_packs", "country"}`` (#766):
            the landmarks among which the pack's petrol stations and bus
            stops are placed, on ground levelled for them
            (``services.prepared_ground``). ``None`` changes nothing.

    Returns:
        Dict with heightmap data and metadata
    """
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp())

    # 0. Normalize target_size to (px_x, px_z) and snap each axis.
    # target_size is the output heightmap dimension in pixels; an N-face
    # terrain needs an (N+1)-pixel heightmap. Snap the face count to a valid
    # tile multiple (×128), then add 1 back for the vertex/pixel count.
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    original_size = target_size
    size_x = snap_to_tile_multiple(target_size[0] - 1) + 1
    size_z = snap_to_tile_multiple(target_size[1] - 1) + 1
    target_size = (size_x, size_z)

    if target_size != original_size:
        logger.info(
            f"Snapped heightmap size from {original_size[0]}x{original_size[1]} "
            f"to {size_x}x{size_z} "
            f"(terrain grid size must be a multiple of 128 faces)"
        )
        if job:
            job.add_log(
                f"Adjusted heightmap size: {original_size[0]}x{original_size[1]} → "
                f"{size_x}x{size_z} (terrain grid size must be a multiple of 128 faces)"
            )

    # 1. Parse GeoTIFF
    logger.info("Parsing DEM data...")
    if job:
        job.add_log(f"Validating elevation data ({len(dem_bytes) / 1024 / 1024:.1f} MB)...")
        job.progress = 42
    elevation, metadata = geotiff_to_array(dem_bytes)

    # Free the raw GeoTIFF bytes now that we have the numpy array.
    # For large Sweden STAC tiles this can be ~192 MB.
    del dem_bytes
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass  # Not on glibc (e.g. musl/macOS) — skip

    if job:
        job.add_log(
            f"Elevation parsed: {elevation.shape[1]}×{elevation.shape[0]} pixels, "
            f"range {np.nanmin(elevation):.1f}m – {np.nanmax(elevation):.1f}m"
        )

    # 2. Resample
    logger.info(f"Resampling to {size_x}x{size_z}...")
    if job:
        job.add_log(f"Resampling elevation data to {size_x}x{size_z} pixels...")
        job.progress = 45
    # The roads as they arrived (WGS84), for the road bed in step 5a.
    road_features_wgs84 = road_features
    # And the water, for the stream crossings (#336).
    water_features_wgs84 = water_features
    if transformer is not None:
        elevation, metadata = warp_dem_to_terrain(
            elevation, metadata, transformer, target_size,
        )
        # The raster is now the terrain rectangle in a projected CRS, so the
        # features have to be in that CRS too before they can be rasterised
        # onto it.
        road_features = project_features_to_terrain(road_features, transformer)
        water_features = project_features_to_terrain(water_features, transformer)
    else:
        elevation, metadata = resample_dem(
            elevation, metadata, target_resolution_m, target_size,
        )

    # #878: the cliffs of the ground as it was, before a lake, a road bed or
    # a plot is cut into it, for the surface masks.
    from services.natural_walls import natural_walls_step

    natural_walls = natural_walls_step(elevation, target_resolution_m)

    # Kept for step 5a: whether any road was drawn at all.
    road_mask: np.ndarray | None = None

    # 3. Flatten roads
    #
    # On the warped terrain raster the roads get a bed instead, in step 5a,
    # after the water is carved and the final smoothing has run (#317): this
    # step only smooths the ground along a road and leaves the slope across
    # it, which is how the ground came to stand above the road's edge. It
    # remains for callers without a terrain transformer.
    has_roads = bool(road_features and road_features.get("features"))
    bed_roads = (
        has_roads
        and transformer is not None
        and bool(metadata.get("warped_to_terrain"))
        and bool(getattr(transformer, "terrain_size_m", None))
    )
    # #355: the track bed, on the same terms as the road bed.
    bed_rails = (
        bool(rail_features and rail_features.get("features"))
        and transformer is not None
        and bool(metadata.get("warped_to_terrain"))
        and bool(getattr(transformer, "terrain_size_m", None))
    )
    if has_roads and not bed_roads:
        logger.info("Flattening terrain along roads...")
        if job:
            job.add_log(f"Flattening terrain along {len(road_features['features'])} road segments...")
            job.progress = 50
        bbox_tuple = terrain_raster_bounds(metadata, transformer)
        if bbox_tuple:
            road_mask = rasterize_features_to_mask(
                road_features,
                elevation.shape[1], elevation.shape[0],
                bbox_tuple,
                buffer_px=2,
                vertices=True,
            )
            elevation = flatten_roads_in_heightmap(
                elevation, road_mask, road_width_px=3, smooth_radius=5,
            )

    # Union of every water mask, kept for the land-datum shift in step 5b
    # (issue #165) so "lowest land" ignores carved lake and sea beds.
    # Issue #193: set when a qualifying open sea was carved, which changes
    # which elevation becomes world Y=0 (see compute_land_datum below).
    is_coastal_map = False
    # Kept as bool, not the rasterizers' uint8 — see compute_land_datum (#183).
    water_mask_union: np.ndarray | None = None
    # #308: the vertices carved as a sea bed or a standing-water bed. Not
    # the river bands (a ditch is 1.5 m wide and is drawn 4 m wide here)
    # and not wetland, which is ground. The forest planter keeps its
    # trees off this: the sea is often no polygon at all, only a
    # coastline and a flood fill, so nothing else knows where it is.
    water_bed_mask: np.ndarray | None = None
    # #492: each standing-water pixel's water level, NaN elsewhere; None
    # when no lake was carved.
    lake_level: np.ndarray | None = None
    # #569: every carved flowing line's water level along it (see
    # carve_flowing_water's profiles_out; None when the carve did not run or
    # failed), and the level of each river area carved flat (NaN elsewhere;
    # None when there is none). Kept apart from ``lake_level``: a river
    # area's ring reads only its own level.
    river_profiles: list | None = None
    flat_area_level: np.ndarray | None = None
    sloping_area_mask: np.ndarray | None = None
    # #622: where the streams are left dry for a large building.
    stream_gap: np.ndarray | None = None
    # #391: the open sea that was carved, for the surface masks: on an OSM
    # map it is only a coastline line and a flood fill, so nothing
    # downstream can find it again from the features.
    sea_bed_mask: np.ndarray | None = None
    # #336: water with no channel to pipe under a road (lakes, river areas,
    # wetlands, the sea).
    crossing_blocked: np.ndarray | None = None

    # 4. Level water bodies — four passes, one per water type, so each
    # gets its own depth ceiling and rivers don't get merged into adjacent
    # lakes by the connected-component labelling.
    if water_features and water_features.get("features"):
        logger.info("Leveling water bodies...")
        if job:
            job.add_log(f"Leveling {len(water_features['features'])} water bodies...")
            job.progress = 53
        bbox_tuple = terrain_raster_bounds(metadata, transformer)
        if bbox_tuple:
            arr_h, arr_w = elevation.shape

            lake_mask = rasterize_features_to_mask(
                water_features, arr_w, arr_h, bbox_tuple,
                filter_tags=STANDING_WATER_TAGS, vertices=True,
            )
            # #315: a river drawn as an area is flowing water. It leaves the
            # lake pass (which gave it, and any lake it touched, one level)
            # and follows the profile of its centre line instead.
            river_area_mask = _rasterize_flowing_area_mask(
                water_features, arr_w, arr_h, bbox_tuple, vertices=True,
            )
            if river_area_mask.any():
                lake_mask[river_area_mask] = 0
            river_mask = _rasterize_river_mask(
                water_features, arr_w, arr_h, bbox_tuple, target_resolution_m,
                vertices=True,
            )
            wetland_mask = rasterize_features_to_mask(
                water_features, arr_w, arr_h, bbox_tuple,
                filter_tags={"water_type": ["wetland"]}, vertices=True,
            )
            sea_mask = _synthesize_sea_mask(
                water_features, elevation, bbox_tuple, target_resolution_m,
            )
            # Issue #193: a sea gets a shelf-then-dropoff profile, not the
            # lake ramp, and only where it is genuinely open sea.
            sea_mask = qualifying_sea_regions(sea_mask)

            # Carve each type with its own depth ceiling. Order matters only
            # where masks overlap (a river crossing a lake gets overwritten
            # by the lake pass — desirable).
            # Shore slope, not max depth, is what decides how deep a small
            # water body actually gets: depth ramps linearly from the shore, so
            # a lake only reaches max_depth if it is max_depth/slope metres from
            # shore to centre. Lakes were carved at 0.3 m/m before #160, which
            # left typical inland lakes far shallower than their 8 m ceiling.
            if sea_mask.sum():
                sea_bool = sea_mask.astype(bool)
                water_mask_union = (
                    sea_bool if water_mask_union is None
                    else (water_mask_union | sea_bool)
                )
                water_bed_mask = sea_bool.copy()
                sea_bed_mask = sea_bool.copy()
                is_coastal_map = True
                logger.info(
                    f"Carving sea bathymetry: {int(sea_mask.sum())} px "
                    f"({sea_mask.mean()*100:.1f}% of the map), "
                    f"{SEA_SHELF_DEPTH_M:.0f} m shelf over "
                    f"{SEA_SHELF_WIDTH_M:.0f} m then dropping to "
                    f"{SEA_MIN_DEPTH_M:.0f}-{SEA_MAX_DEPTH_M:.0f} m"
                )
                if job:
                    job.add_log(
                        f"Coastal map: carving sea bed under "
                        f"{sea_mask.mean()*100:.0f}% of the terrain",
                        "info",
                    )
                elevation = carve_sea_bathymetry(
                    elevation, sea_mask, target_resolution_m,
                )

            # Issue #215: the sea has already been carved to its own profile
            # above, and must not be carved a second time by the lake pass.
            # A provider's sea polygons carry `natural: "water"` (Marktacke
            # "Hav" and OSM `natural=coastline` areas both do), which the lake
            # filter matches, so every sea pixel was re-levelled and dropped a
            # further LAKE_MAX_DEPTH_M below the sea floor: the Gotska Sandon
            # map bottomed out at -115 m against a 100 m ceiling, with 91% of
            # the map below it. Latent until v1.16.2 fixed the DEM bounds CRS
            # and the lake mask started rasterising on Swedish maps at all.
            if sea_mask.sum():
                keep = ~sea_mask.astype(bool)
                for _m in (river_mask, wetland_mask, lake_mask):
                    _m &= keep
                river_area_mask &= keep
            crossing_blocked = _crossing_blocked(
                water_features, bbox_tuple, target_resolution_m,
                lake_mask, wetland_mask, sea_mask, river_area_mask,
            )

            # #304: rivers and streams follow the ground downhill, each line
            # its own profile; only standing water is levelled per region.
            # The band mask stays the river mask the rest of the pipeline
            # knows (road bed, pads, ditches, the forest planter).
            if river_mask.sum() or river_area_mask.any():
                river_bool = river_mask.astype(bool) | river_area_mask
                water_mask_union = (
                    river_bool if water_mask_union is None
                    else (water_mask_union | river_bool)
                )
                if river_area_mask.any():
                    # A river area is a water bed: no trees in it (#308).
                    water_bed_mask = (
                        river_area_mask.copy() if water_bed_mask is None
                        else (water_bed_mask | river_area_mask)
                    )
                if river_area_mask.any():
                    flat_area_level = np.full(elevation.shape, np.nan, dtype=np.float64)
                carved_profiles: list = []
                carve_outcome: dict = {}
                # #622: a large building on a stream is kept; the stream is
                # not carved through it.
                stream_gap = _stream_gap_step(
                    building_features, transformer, metadata, elevation.shape,
                    target_resolution_m,
                )
                elevation = _carve_flowing_water_step(
                    elevation, water_features, bbox_tuple,
                    target_resolution_m, sea_mask, job, standing_mask=lake_mask,
                    area_mask=river_area_mask, profiles_out=carved_profiles,
                    flat_area_level_out=flat_area_level, outcome=carve_outcome,
                    field_mask=_crop_field_mask_step(
                        field_features, land_use_features, elevation.shape, bbox_tuple,
                        transformer,
                    ),
                    stream_gap_mask=stream_gap,
                )
                # #569: None (no water planned, the lines stay bare splines)
                # when the carve failed.
                if carve_outcome.get("ok"):
                    river_profiles = carved_profiles
                else:
                    flat_area_level = None
                if river_area_mask.any():
                    # #569: the river areas with no single level: flowing
                    # water across their whole width is step 2.
                    sloping_area_mask = river_area_mask.copy()
                    if flat_area_level is not None:
                        sloping_area_mask &= ~np.isfinite(flat_area_level)

            # #628: a wetland is levelled after the carve, and its bowl and
            # its shore blend used to wipe out a stream's channel in it and
            # beside it (the water then stopped for tens of metres). The
            # carved lines and their banks are left out of the levelling:
            # a stream keeps its trench, and its water, through a bog.
            flow_band = None
            if river_profiles is not None and river_mask.sum() and wetland_mask.sum():
                flow_band = flow_band_mask(river_mask)

            for mask, max_depth, slope, label in (
                (wetland_mask, 1.0, 0.3, "wetland"),
                (
                    lake_mask,
                    LAKE_MAX_DEPTH_M,
                    LAKE_SHORE_SLOPE_M_PER_M,
                    "lake/pond/reservoir",
                ),
            ):
                if mask.sum() == 0:
                    continue
                mask_bool = mask.astype(bool)
                water_mask_union = (
                    mask_bool if water_mask_union is None
                    else (water_mask_union | mask_bool)
                )
                if mask is lake_mask:
                    water_bed_mask = (
                        mask_bool if water_bed_mask is None
                        else (water_bed_mask | mask_bool)
                    )
                logger.info(
                    f"Carving bathymetry for {label} mask: "
                    f"{int(mask.sum())} px, max_depth={max_depth} m, "
                    f"shore_slope={slope} m/m"
                )
                level_out = None
                if mask is lake_mask:
                    # #492: the level each lake is carved below, for its spline.
                    lake_level = np.full(elevation.shape, np.nan, dtype=np.float64)
                    level_out = lake_level
                elevation = flatten_water_in_heightmap(
                    elevation,
                    mask,
                    transition_px=LAKE_SHORE_BLEND_PX,
                    pixel_size_m=target_resolution_m,
                    max_depth_m=max_depth,
                    shore_slope_m_per_m=slope,
                    level_out=level_out,
                    keep_mask=flow_band if mask is wetland_mask else None,
                    # #903: a lake's water is written below its level.
                    surface_drop_m=LAKE_SURFACE_BELOW_LEVEL_M if mask is lake_mask else 0.0,
                )

    if flat_area_level is not None and lake_level is not None:
        # A lake is levelled after the carve: its own level wins its pixels.
        flat_area_level[np.isfinite(lake_level)] = np.nan
    if flat_area_level is not None and not np.isfinite(flat_area_level).any():
        flat_area_level = None

    # 5. Light smoothing pass
    logger.info("Applying final smoothing...")
    if job:
        job.add_log("Applying final terrain smoothing...")
        job.progress = 55
    elevation = parallel_gaussian_filter(elevation, sigma=0.5)

    # 5'. #605: the dams, raised as embankments over the carved water. After
    # the smoothing, so the crest stays level, and before the road bed, so a
    # road along a dam is laid on its crest.
    dam_result = _raise_dams_step(
        elevation, dam_features, transformer, metadata, target_resolution_m,
        lake_level, flat_area_level, river_profiles, job,
    )
    if dam_result is not None:
        elevation = dam_result.pop("elevation")
        if water_mask_union is not None:
            # The crest is dry land now: the road bed and the pads treat it so.
            water_mask_union = water_mask_union & ~dam_result["crest"]

    # 5''. #622: the buildings that would stand in the water just carved are
    # skipped, before the banks of the lakes (#646), the road bed (its
    # ditches keep off buildings) and the pads. Measured: ground below the water inside the water as written.
    in_water_stats = _skip_wet_buildings_step(
        elevation, building_features, transformer, metadata, target_resolution_m,
        water_features_wgs84, lake_level, flat_area_level, river_profiles,
        sea_bed_mask, sloping_area_mask, stream_gap, job, dam_features=dam_features,
    )

    # 5''+. #726: a building whose prefab's box stands on a built road gives
    # way to it, before the road bed (which keeps off a building's ground)
    # and the pads (which keep off the road).
    on_road_stats = _skip_buildings_on_roads_step(
        building_features, road_features if bed_roads else None, transformer, metadata, job,
    )

    # 5'+. #646: the shore of every lake and flat river area holds its
    # water: a bank where the ground at the ring lies below the level (an
    # outlet over a fall, a channel cut through the shore). After the dams,
    # whose crests it leaves alone, and after the buildings were tested
    # against the water: one that stands under a lake's level is skipped
    # there, not lifted here, and the slope of the bank is laid round the
    # ones that are kept. Before the road bed, which is laid on the bank.
    rim_result = _hold_lake_rims_step(
        elevation, lake_level, flat_area_level, river_profiles, target_resolution_m,
        sea_bed_mask, None if dam_result is None else dam_result["crest"],
        sloping_area_mask, job,
        buildings=(building_features or {}).get("buildings"),
        road_features=road_features_wgs84 if bed_roads else None,
        rail_features=rail_features if bed_rails else None,
        transformer=transformer,
    )
    if rim_result is not None:
        elevation = rim_result.pop("elevation")

    # 5a. The road bed (#317): level ground under every road, at the height
    # the road's spline will read from this same raster. After the final
    # smoothing pass, which would tilt it again, and before the plots are
    # levelled, so that a building is seated on the ground the street leaves.
    bed_stats: dict | None = None
    street_bed: np.ndarray | None = None
    ditch_mask: np.ndarray | None = None
    ditch_entrances: list = []
    # #488: the ditches between crop fields (cells, lines, crossings).
    field_ditch_mask: np.ndarray | None = None
    field_ditch_lines: list = []
    field_ditch_crossings: list = []
    bed_reshaped: np.ndarray | None = None
    before_bed: np.ndarray | None = None
    buildings = (building_features or {}).get("buildings")
    stream_crossings: list = []
    # #668: the fords shaped where a path goes through a small stream.
    path_fords: list = []
    rail_bed: dict | None = None
    # #375: the decks over the bridge ways, in plan; their heights are set
    # by the bed, from the roads that arrive at them.
    bridges: list = []
    bridge_plan_stats: dict = {}
    if bed_roads:
        bridges, bridge_plan_stats = _plan_bridges_step(
            road_features_wgs84, transformer, job, water_features_wgs84)
    if bed_roads or bed_rails:
        open_mask = None
        if bed_roads or bed_rails:
            stream_crossings, open_mask = _stream_crossings_step(
                road_features_wgs84 if bed_roads else None, water_features_wgs84,
                transformer, elevation.shape, target_resolution_m, water_mask_union,
                crossing_blocked, job,
                rail_features=rail_features if bed_rails else None,
                bridges=bridges,
            )
        field_plan = (
            _field_ditch_plan_step(
                field_features, land_use_features, road_features_wgs84 if bed_roads else None,
                rail_features if bed_rails else None, transformer, job,
            ) if field_ditches and bed_roads else None
        )
        field_out: dict = {}
        before_bed = elevation
        elevation, bed_stats, road_mask, street_bed, ditch_mask, ditch_entrances = _road_bed_step(
            elevation, road_features_wgs84 if bed_roads else None, transformer,
            target_resolution_m, water_mask_union, job, buildings=buildings,
            no_ditch_land=_no_ditch_land_mask(
                road_features_wgs84, land_use_features, transformer, metadata,
                elevation.shape,
            ) if bed_roads else None,
            open_mask=open_mask,
            rail_features=rail_features if bed_rails else None,
            bridges=bridges,
            field_ditches=(field_plan or {}).get("lines") or None,
            field_out=field_out,
            water_features_wgs84=water_features_wgs84 if bed_roads else None,
            crossing_blocked=crossing_blocked,
        )
        path_fords = field_out.get("fords") or []
        del open_mask
        if path_fords and rim_result is not None and transformer is not None:
            # #692: a ford's ramps never cut a lake's raised bank under the
            # water's level.
            try:
                from services.lake_rims import hold_rim_under_fords

                held = hold_rim_under_fords(
                    rim_result, elevation, before_bed, path_fords,
                    transformer.terrain_size_m,
                )
                if held["cells"]:
                    rim_result["stats"]["ford_rim_cells_held"] = held["cells"]
            except Exception:  # noqa: BLE001 - the ford is left as it was cut
                logger.warning("The banks under the fords could not be held", exc_info=True)
        field_ditch_mask = field_out.get("mask")
        if field_plan is not None and bed_stats is not None:
            field_ditch_lines, field_ditch_crossings = _field_ditch_results(
                field_plan, field_ditch_mask, bed_stats, transformer, target_resolution_m, job,
            )
            if field_ditch_mask is not None and field_ditch_mask.any():
                # Trees and shrubs keep off it as off a road ditch.
                ditch_mask = field_ditch_mask if ditch_mask is None else (ditch_mask | field_ditch_mask)
        if bed_stats is not None:
            # #434: what the bed moved, for the surface masks.
            from services.road_bed import reshaped_ground

            bed_reshaped = reshaped_ground(before_bed, elevation)
        if bed_stats is None:
            # No embankment over the streams, so nothing for a pipe to run
            # under.
            stream_crossings = []
        else:
            rail_bed = bed_stats.pop("rail", None)
        if rail_bed is not None:
            # The top of the track bed is kept as it is by the plots
            # levelled next (#309), as a street's is.
            rail_top = rail_bed.pop("flat")
            rail_bed.pop("touched", None)
            street_bed = rail_top if street_bed is None else (street_bed | rail_top)
        if bridges and bed_stats is not None:
            # #375: the ground the bed cut under a deck is not put back by
            # a plot levelled beside it.
            try:
                from services.road_bridges import deck_footprints

                decks = deck_footprints(bridges, elevation.shape, transformer.terrain_size_m)
                street_bed = decks if street_bed is None else (street_bed | decks)
            except Exception:  # noqa: BLE001 - the plots are levelled all the same
                logger.warning("Could not keep the plots off the bridge decks", exc_info=True)

    if dam_result is not None:
        # #605: the crest is kept as it is by the plots levelled next, as a
        # street's is.
        street_bed = dam_result["crest"] if street_bed is None else (street_bed | dam_result["crest"])

    # 5a'. #664: the stream's bed narrows to the mouth of a large pipe, and
    # the pipes' chains end at the foot of the embankment's slope, read on
    # the ground the road bed left. Before the plots: a pad levelled next
    # stays exactly flat.
    if stream_crossings and river_profiles:
        elevation = _narrow_large_mouths_step(
            elevation, stream_crossings, river_profiles, transformer, crossing_blocked, job,
        )

    # 5b. Level the ground under buildings with a shallow foundation (#309).
    # After the roads, the water and the final smoothing pass: each of those
    # is a blur that would tilt a pad again, and a pad that is not exactly
    # flat is a wall hanging in the air. Only the datum shift (a constant)
    # and the 16-bit encoding come after this.
    pad_stats: dict | None = None
    if buildings:
        elevation, pad_stats = _seat_buildings_step(
            elevation, buildings, transformer, metadata, target_resolution_m,
            road_features, road_mask, water_mask_union, job,
            street_bed=street_bed,
            before_bed=before_bed if bed_stats else None,
        )
    del before_bed

    # 5b+. #766: the pack's petrol stations and bus stops, on level ground.
    prepared = None
    if level_objects:
        from services.prepared_ground import prepare_ground_step

        elevation, prepared = prepare_ground_step(
            elevation, level_objects, buildings, transformer, metadata,
            target_resolution_m, road_features, road_features_wgs84, water_mask_union,
            street_bed, job, rail_features=rail_features,
        )

    # 5b'. #565: level the ground under sports pitches and tracks. After the
    # buildings, whose ground (and streets, water, rail beds) it never moves,
    # nor what was prepared just above (#795).
    site_pad_stats: dict | None = None
    if land_use_features and land_use_features.get("features"):
        from services.site_pads import level_site_pads_step

        elevation, site_pad_stats = level_site_pads_step(
            elevation, land_use_features, buildings, transformer, metadata,
            target_resolution_m, road_features, water_mask_union, street_bed, job,
            prepared=prepared,
        )

    # #646: what the road bed, the pads and the fords left of the banks.
    if rim_result is not None:
        from services.lake_rims import bank_after

        try:
            bank_after(rim_result, elevation, stream_crossings, target_resolution_m)
        except Exception:  # noqa: BLE001 - a count for the metadata only
            logger.warning("The banks of the lakes could not be checked again", exc_info=True)

    # 5c. Re-datum the terrain so the lowest LAND point becomes world Y = 0
    # (issue #165). For a coastal map the lowest land is already ~0 m, so this
    # is a no-op and sea level still lines up with the engine ocean plane. For
    # an inland map it is the difference between a terrain that sits on the
    # ground and one that floats hundreds of metres above it.
    absolute_min = float(np.min(elevation))
    absolute_max = float(np.max(elevation))
    if is_coastal_map:
        # Issue #193. On a coastal map mean sea level *is* world Y=0: the
        # engine's ocean plane is fixed there, so the water surface has to sit
        # on it with the floor below and the land above. Using the lowest land
        # instead (the #165 rule) shifts the whole terrain up by the height of
        # the lowest beach and pushes the carved sea floor with it, which is
        # what made the sea read as flat at Y=0.
        #
        # #165 still governs inland maps, where there is no ocean plane to
        # meet and the lowest land must become Y=0 or the terrain floats.
        land_datum = 0.0
        logger.info(
            "Coastal map: mean sea level (0 m) becomes world Y=0, so the "
            "carved sea bed is negative and meets the engine ocean plane"
        )
    else:
        land_datum = compute_land_datum(elevation, water_mask_union)
    if land_datum:
        elevation = elevation - land_datum
        if lake_level is not None:
            lake_level = lake_level - land_datum
        # #569: the river levels are on the same datum as the ground.
        if flat_area_level is not None:
            flat_area_level = flat_area_level - land_datum
        if stream_crossings:
            # #664: and the beds read at the large culverts' mouths.
            from services.culverts import shift_large_mouths

            shift_large_mouths(stream_crossings, land_datum)
        for profile in river_profiles or ():
            profile["level"] = profile["level"] - land_datum
            if profile.get("surface_level") is not None:
                profile["surface_level"] = profile["surface_level"] - land_datum
    if bridges:
        from services.road_bridges import shift_datum

        shift_datum(bridges, land_datum)
    logger.info(
        f"Land datum: lowest land {land_datum:.1f} m becomes world Y=0 "
        f"(absolute terrain span {absolute_min:.1f}–{absolute_max:.1f} m → "
        f"editor span {absolute_min - land_datum:.1f}–"
        f"{absolute_max - land_datum:.1f} m)"
    )
    if job:
        job.add_log(
            f"Zeroed terrain to lowest land: {land_datum:.1f} m above sea level "
            f"is now world Y=0",
            "info",
        )

    # 6. Normalise to 16-bit
    if job:
        job.progress = 56
    heightmap, height_info = generate_heightmap_from_array(elevation)
    height_info["land_datum_m"] = land_datum
    # Issue #193: records which datum rule applied, so the generated metadata
    # says whether this map was treated as coastal (sea level = Y=0) or inland
    # (lowest land = Y=0). Verifiable without re-running the pipeline.
    height_info["is_coastal_map"] = bool(is_coastal_map)
    height_info["absolute_min_elevation"] = absolute_min
    height_info["absolute_max_elevation"] = absolute_max
    # #309: how much ground was moved to seat buildings, for the metadata.
    if pad_stats is not None:
        height_info["building_pads"] = pad_stats
    # #565: and to level the pitches. Absent on a map without one.
    if site_pad_stats is not None:
        height_info["site_pads"] = site_pad_stats
    # #317: how much ground the road bed moved.
    if bed_stats is not None:
        height_info["road_bed"] = bed_stats
    # #355: and the track bed. Absent on a map without rail.
    if rail_bed is not None:
        height_info["rail_bed"] = rail_bed
    # #605: and the dams. Absent on a map without one.
    if dam_result is not None:
        height_info["dams"] = dam_result["stats"]
    # #646: and the banks that hold the lakes. Absent when none was needed.
    if rim_result is not None:
        height_info["lake_rims"] = rim_result["stats"]

    # 7. Export
    if job:
        job.add_log("Saving heightmap files...")
        job.progress = 57
    png_path = save_heightmap_png(heightmap, str(output_dir / "heightmap.png"))
    asc_path = save_heightmap_asc(
        heightmap, str(output_dir / "heightmap.asc"),
        cellsize=target_resolution_m,
        height_scale=height_info["height_scale"],
        height_offset=height_info["height_offset"],
    )
    preview_path = save_heightmap_preview(heightmap, str(output_dir / "heightmap_preview.png"))

    return {
        "heightmap_png": png_path,
        "heightmap_asc": asc_path,
        "heightmap_preview": preview_path,
        # dimensions = heightmap pixels (N+1); terrain_grid_size = faces (N);
        # terrain_size_m = faces × cell (N×C)
        "dimensions": f"{heightmap.shape[1]}x{heightmap.shape[0]}",
        "terrain_grid_size": f"{heightmap.shape[1] - 1}x{heightmap.shape[0] - 1}",
        "terrain_size_m": f"{(heightmap.shape[1] - 1) * target_resolution_m:.0f}x{(heightmap.shape[0] - 1) * target_resolution_m:.0f}",
        "grid_cell_size_m": target_resolution_m,
        # Intermediate arrays for downstream steps (e.g. surface mask generation)
        # so callers don't need to re-parse the DEM from raw bytes.
        "_elevation_array": elevation,
        "_dem_metadata": metadata,
        # #308: bool, the shape of _elevation_array, or None when no sea
        # or standing water was carved.
        "_water_bed_mask": water_bed_mask,
        # #492: float, the shape of _elevation_array: the water level of
        # every standing-water pixel (world Y, after the datum shift), NaN
        # elsewhere. None when no lake was carved.
        "_lake_level": lake_level,
        # #569: the carved flowing lines and their water levels, in this
        # raster's pixels (carve_flowing_water's profiles_out); None when the
        # carve did not run or failed.
        "_river_profiles": river_profiles,
        # #622: bool, the shape of _elevation_array: where a stream is left
        # dry under and round a large building; None without one.
        "_stream_gap_mask": stream_gap,
        # #622: the counts of the buildings skipped for standing in water;
        # None when the test did not run.
        "_buildings_in_water": in_water_stats,
        # #726: the counts of the buildings skipped for standing on a built
        # road; None when the test did not run.
        "_buildings_on_roads": on_road_stats,
        # #569: the level of each river area carved flat (NaN elsewhere), for
        # its Lake Generator; None when there is none.
        "_river_area_level": flat_area_level,
        # #569: the river areas the carve did not level flat (None when
        # there is none). No water is planned in them yet (step 2).
        "_sloping_river_area_mask": (
            sloping_area_mask if sloping_area_mask is not None and sloping_area_mask.any()
            else None
        ),
        # #391: bool, the shape of _elevation_array, the open sea alone;
        # None on an inland map.
        "_sea_mask": sea_bed_mask,
        # #332: bool, the shape of _elevation_array, the vertices cut as a
        # ditch beside a road; None without one. The forests keep off it.
        "_ditch_mask": ditch_mask,
        # #434: bool, the shape of _elevation_array, the vertices the road
        # bed step moved (bed, shoulders, ditches, fills); None without one.
        # The surface masks paint no slope rock on it.
        "_road_bed_reshaped": bed_reshaped,
        # #878: uint8, one less than _elevation_array on each axis (faces):
        # the source elevation's slope in degrees on its natural walls, 0
        # elsewhere (``natural_walls``); None when it could not be read.
        "_natural_walls": natural_walls,
        # #605: bool, the shape of _elevation_array: the dams' crests and
        # every cell their embankments raised; None without a dam. #646:
        # _dam_reshaped also holds the cells the lake banks raised.
        "_dam_crest": None if dam_result is None else dam_result["crest"],
        "_dam_reshaped": _earthworks(dam_result, rim_result),
        "_ditch_entrances": ditch_entrances,
        # #336: the road/stream crossings the bed was laid over, where the
        # culverts go (``stream_crossings.find_stream_crossings``).
        "_stream_crossings": stream_crossings,
        # #668: the fords the bed shaped (``path_fords.shape_fords``'
        # records, local metres): the roads layer puts spline points there.
        "_path_fords": path_fords,
        # #766: the petrol stations and stops placed on levelled ground
        # (``prepared_ground.PreparedGround``), or None.
        "_prepared_ground": prepared,
        # #375: the bridge decks, seated by the bed (heights on the final
        # datum), for the roads layer, and the planning numbers.
        "_road_bridges": bridges,
        "_road_bridge_plan_stats": bridge_plan_stats,
        # #488: bool, the shape of _elevation_array, the vertices cut as a
        # ditch between two crop fields (also in _ditch_mask); None without.
        "_field_ditch_mask": field_ditch_mask,
        # #488: the field ditches' lines (shapely, local metres) and the
        # roads they pass under (stream-crossing records, for the pipes).
        "_field_ditch_lines": field_ditch_lines,
        "_field_ditch_crossings": field_ditch_crossings,
        **height_info,
    }
