"""
Geographic coordinate and bounding box utilities.

Shared helpers for CRS transformations, bbox conversions,
and distance/dimension estimations.
"""

from __future__ import annotations

import math

from pyproj import Transformer

from config.elevation import (
    ELEVATION_FETCH_PAD_M, ELEVATION_MIN_PAD_M, ELEVATION_MIN_PAD_PX,
)

BBox = tuple[float, float, float, float]


def transform_bbox_to_crs(
    bbox_wgs84: tuple[float, float, float, float],
    target_crs: str,
) -> tuple[float, float, float, float]:
    """The box in ``target_crs`` that holds a whole WGS84 bbox (west, south,
    east, north). Two corners are not enough: far from the projection's central
    meridian the bbox lies at an angle to the grid, 14 degrees in Kirkenes (#829)."""
    return bounds_in_crs(bbox_wgs84, "EPSG:4326", target_crs)


def bounds_in_crs(bbox: BBox, src_crs: str, dst_crs: str) -> BBox:
    """The box in ``dst_crs`` that holds a whole box in ``src_crs``, its curved
    edges included."""
    return Transformer.from_crs(src_crs, dst_crs, always_xy=True).transform_bounds(
        *bbox, densify_pts=21)


def fetch_box(
    bbox_wgs84: BBox, terrain: BBox, crs: str, width: int, height: int,
    resolution_m: float,
) -> tuple[BBox, int, int]:
    """The box in ``crs`` to fetch the elevation over, ``terrain`` with a margin,
    and the raster size to ask for (never more than ``width`` x ``height``).

    ``bbox_wgs84`` is the terrain's WGS84 envelope, ``width`` x ``height`` the
    raster size worked out for it, ``resolution_m`` the source's own.

    The box between the envelope's south-west and north-east corners is what
    every map was fetched over before #829. Where it holds the terrain with room
    for the warp it is still used, so those maps do not change. Else the terrain
    itself is taken: the box around the whole envelope is up to twice its area.
    """
    west, south, east, north = bbox_wgs84
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_min, y_min = to_crs.transform(west, south)
    x_max, y_max = to_crs.transform(east, north)
    need = max(
        ELEVATION_MIN_PAD_M,
        ELEVATION_MIN_PAD_PX * max((x_max - x_min) / width, (y_max - y_min) / height),
    )
    if (x_min <= terrain[0] - need and y_min <= terrain[1] - need
            and x_max >= terrain[2] + need and y_max >= terrain[3] + need):
        return (x_min, y_min, x_max, y_max), width, height
    pad = ELEVATION_FETCH_PAD_M
    box = (terrain[0] - pad, terrain[1] - pad, terrain[2] + pad, terrain[3] + pad)
    return (
        box,
        min(width, max(64, int((box[2] - box[0]) / resolution_m))),
        min(height, max(64, int((box[3] - box[1]) / resolution_m))),
    )


def grid_box(terrain: BBox, cell_m: float) -> tuple[BBox, int, int]:
    """``terrain`` with its margin at ``cell_m`` per pixel, and that raster's
    size (#836). Half a cell more than the margin, so a pixel's centre lies on
    every vertex of the terrain and the warp has nothing to interpolate."""
    pad = ELEVATION_FETCH_PAD_M + cell_m / 2
    x_min, y_min = terrain[0] - pad, terrain[1] - pad
    width = math.ceil(round((terrain[2] + pad - x_min) / cell_m, 6))
    height = math.ceil(round((terrain[3] + pad - y_min) / cell_m, 6))
    return (x_min, y_min, x_min + width * cell_m, y_min + height * cell_m), width, height


def bbox_dict_to_tuple(bbox: dict) -> tuple[float, float, float, float]:
    """Convert bbox dict {west, south, east, north} to tuple (west, south, east, north)."""
    return (bbox["west"], bbox["south"], bbox["east"], bbox["north"])


def estimate_bbox_dimensions_m(bbox: dict) -> tuple[float, float]:
    """
    Estimate the width and height of a WGS84 bbox in metres.

    Args:
        bbox: Dict with west, south, east, north in EPSG:4326

    Returns:
        (width_m, height_m)
    """
    lat_mid = (bbox["south"] + bbox["north"]) / 2
    m_per_deg_lat = 111320
    m_per_deg_lng = 111320 * math.cos(math.radians(lat_mid))
    width_m = (bbox["east"] - bbox["west"]) * m_per_deg_lng
    height_m = (bbox["north"] - bbox["south"]) * m_per_deg_lat
    return (width_m, height_m)


def bbox_to_overpass_str(bbox: dict) -> str:
    """Convert bbox dict to Overpass bbox string (south,west,north,east)."""
    return f"{bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']}"
