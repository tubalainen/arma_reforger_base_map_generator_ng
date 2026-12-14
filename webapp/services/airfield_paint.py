"""The airfield's paved ground as one solid shape (#464).

#425 painted the runways, taxiways and aprons Concrete_02 by moving the road
paint's asphalt onto a concrete mask. The road paint draws each segment of a
line on its own, on whole-pixel vertices (``rasterize_lines_per_feature_width``):
a densified 46 m runway came out with one-pixel cracks across it at the joins,
each crack an even split with grass after the road fade, and with edges that
wandered by the pixel snapping of every vertex. On the owner's E2E map
(SE_59N_13E, v1.39.0) more than half the cross-sections of the imported
runway dipped below full concrete, the edges wandered 9 m from straight, and
where a taxiway curve met a runway end the two buffered lines left a grass
island of 490 and 610 m^2 between them.

Arland, measured from its terrain (Concrete_02 weights in the _layer.edds of
data011.pak): one solid area, no dip below 240 inside a runway, a 1.5 m blend
at the edge, the edge straight to 0.4 m, and no grass island under 7900 m^2.

So the airfield is built here as geometry in pixel units: each runway and
taxiway buffered from its exact centre line at its built width (a runway with
square ends, a taxiway with round ones), unioned with the aprons, closed by a
few metres (fillets in the inside corners, slivers between lines shut), its
small holes filled, and rasterised once. The caller paints every cell of it
concrete at full weight and nothing else (``stamp_airfield_concrete``).
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from rasterio import features as rio_features
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely import transform
from shapely.ops import unary_union

# Inside corners where a taxiway leaves a runway or an apron get a fillet of
# this radius, and a gap narrower than twice it between two paved lines is
# shut. Arland's junctions are rounded like this.
AIRFIELD_FILLET_M = 5.0
# A hole inside the paved ground smaller than this is paved too. The owner's
# map had two of 487 and 614 m^2 (the grass islands at its runway ends); the
# smallest infield on Arland is 7923 m^2.
AIRFIELD_HOLE_MAX_M2 = 2500.0


def _to_pixels(bbox_wgs84: tuple[float, float, float, float], width: int, height: int):
    """WGS84 -> continuous pixel coordinates: x right, y down, the corner of
    pixel (0, 0) at (0, 0), its centre at (0.5, 0.5). The same linear map as
    the rest of the masks, without snapping a vertex to a whole pixel."""
    west, south, east, north = bbox_wgs84
    sx = width / (east - west)
    sy = height / (north - south)

    def project(xy: np.ndarray) -> np.ndarray:
        return np.column_stack(((xy[:, 0] - west) * sx, (north - xy[:, 1]) * sy))

    return project


def _fill_small_holes(geom, max_area_px: float):
    def fill(p: Polygon) -> Polygon:
        keep = [r for r in p.interiors if Polygon(r).area >= max_area_px]
        return Polygon(p.exterior, keep)

    if isinstance(geom, Polygon):
        return fill(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([fill(p) for p in geom.geoms])
    return geom


def airfield_geometry(
    lines: Iterable[dict],
    aprons: Iterable[dict],
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    cell_size_m: float,
    built_width_m: Callable[[dict], float],
):
    """The paved airfield as one shapely geometry in pixel units, or None.

    ``lines``: the runway and taxiway road features (``highway`` is the
    aeroway value); ``built_width_m(feature)`` the width they are built at.
    ``aprons``: polygon features."""
    project = _to_pixels(bbox_wgs84, width, height)
    return paved_shape(
        (
            (transform(shape(f["geometry"]), project), built_width_m(f) / cell_size_m,
             (f.get("properties") or {}).get("highway") == "runway")
            for f in lines
            if (f or {}).get("geometry") and f["geometry"].get("coordinates")
        ),
        (
            transform(shape(f["geometry"]), project)
            for f in aprons
            if (f or {}).get("geometry") and f["geometry"].get("coordinates")
        ),
        unit_m=cell_size_m,
    )


def paved_shape(lines, aprons, unit_m: float = 1.0):
    """The paved airfield from geometry already in one plane: ``lines`` as
    ``(centre line, built width, is runway)`` and ``aprons`` as polygons,
    all in units of ``unit_m`` metres. Runways get square ends, taxiways
    round ones; the union is closed by ``AIRFIELD_FILLET_M`` and its small
    holes filled. Shared by the concrete paint (pixels) and the runway edge
    lines (#462, terrain-local metres), so the line follows the paint's edge."""
    parts = []
    for line, built_width, runway in lines:
        half = built_width / 2.0
        if half <= 0 or line.is_empty:
            continue
        parts.append(line.buffer(
            half, cap_style="flat" if runway else "round", join_style="round",
        ))
    for apron in aprons:
        parts.append(apron.buffer(0))
    parts = [p for p in parts if not p.is_empty]
    if not parts:
        return None
    paved = unary_union(parts)
    r = AIRFIELD_FILLET_M / unit_m
    # A closing keeps convex corners square (a runway end) and rounds the
    # concave ones.
    paved = paved.buffer(r, join_style="round").buffer(-r, join_style="round")
    return _fill_small_holes(paved, AIRFIELD_HOLE_MAX_M2 / (unit_m ** 2))


def airfield_zone(
    lines: Iterable[dict],
    aprons: Iterable[dict],
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    cell_size_m: float,
    built_width_m: Callable[[dict], float],
) -> np.ndarray:
    """``airfield_geometry`` rasterised: True on every cell whose centre is on
    the paved ground. Hard-edged: no cell is part paved."""
    geom = airfield_geometry(
        lines, aprons, bbox_wgs84, width, height, cell_size_m, built_width_m,
    )
    if geom is None or geom.is_empty:
        return np.zeros((height, width), dtype=bool)
    return rio_features.rasterize(
        [(geom, 1)], out_shape=(height, width), fill=0, dtype="uint8",
    ).astype(bool)
