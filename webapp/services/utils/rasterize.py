"""
Fast GeoJSON-to-raster utilities using PIL.ImageDraw.

Replaces the O(n^2) per-pixel shapely.Point.contains() approach with
vectorized polygon/line drawing, which is orders of magnitude faster.

Used by both heightmap_generator and surface_mask_generator.

Polygon-with-holes handling:
    GeoJSON Polygons store the exterior ring as coordinates[0] and interior
    rings (holes) as coordinates[1..]. PIL's ImageDraw.polygon doesn't
    natively support holes, so we render each polygon feature into its own
    temporary image (exterior=255, holes=0) and OR-composite the result
    into the shared mask. That way a hole in one feature can never erase
    pixels owned by a different feature — critical for cases like Lake
    Storsjön (one polygon with island holes) overlapping a smaller pond
    polygon that happens to sit inside an island.
"""

from __future__ import annotations

from typing import Callable

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from scipy import ndimage


# Two kinds of raster share these functions (#684):
#
# * a **vertex grid** (``vertices=True``): the heightmap and everything
#   registered to it. Its ``width`` samples span the terrain's ``width - 1``
#   cells, so column ``c`` is the ground at ``west + c * range / (width - 1)``:
#   the rule Enfusion reads a heightmap by, and the rule every spline is laid
#   by (``CoordinateTransformer``, ``road_bed``).
# * a **face grid** (the default): the surface masks, one pixel per terrain
#   face, pixel ``c`` the face whose centre is at ``west + (c + 0.5) * range
#   / width``.
#
# Drawing a vertex grid as a face grid put every feature up to half a cell
# (a clipped line up to a whole cell) off its splines towards the map's edges.


def vertex_px(
    x: float, y: float, west: float, north: float, x_range: float, y_range: float,
    width: int, height: int,
) -> tuple[float, float]:
    """A map coordinate as a float (column, row) on a vertex grid of
    ``width`` x ``height`` samples: column ``c`` is ``west + c * x_range /
    (width - 1)`` (#684)."""
    sx = (width - 1) / x_range if width > 1 else 0.0
    sy = (height - 1) / y_range if height > 1 else 0.0
    return (x - west) * sx, (north - y) * sy


def feature_matches_tags(
    feature: dict, filter_tags: dict[str, list[str]] | None,
) -> bool:
    """True when any ``{tag: [allowed values]}`` entry matches the feature's
    properties, or when there is no filter.

    The one definition of the tag filter: the masks use it to pick what
    they rasterise, and callers that must agree with a mask (the forest
    planter with the lake mask, #308) use it on the same features.
    """
    if not filter_tags:
        return True
    props = feature.get("properties", {}) or {}
    return any(
        props.get(tag_key, "") in allowed_values
        for tag_key, allowed_values in filter_tags.items()
    )


def rasterize_features_to_mask(
    geojson: dict,
    width: int,
    height: int,
    bbox_wgs84: tuple[float, float, float, float],
    filter_tags: dict[str, list[str]] | None = None,
    buffer_px: int = 0,
    vertices: bool = False,
) -> np.ndarray:
    """
    Fast rasterization of GeoJSON features to a binary mask using PIL.ImageDraw.

    Args:
        geojson: GeoJSON FeatureCollection
        width: Output raster width in pixels
        height: Output raster height in pixels
        bbox_wgs84: (west, south, east, north) bounding box
        filter_tags: Optional {tag_key: [allowed_values]} to filter features
        buffer_px: For lines, the half-width in pixels; for polygons,
                   morphological dilation iterations after drawing.
        vertices: The raster is a vertex grid (the heightmap's), not a face
                  grid (the surface masks'); see ``vertex_px`` (#684).

    Returns:
        Binary uint8 mask (0 or 1).
    """
    west, south, east, north = bbox_wgs84
    lng_range = east - west
    lat_range = north - south
    if lng_range <= 0 or lat_range <= 0:
        return np.zeros((height, width), dtype=np.uint8)

    # Polygons and lines accumulate into separate images so polygon holes
    # never erase line pixels, then are merged at the end.
    polygon_img = Image.new("L", (width, height), 0)
    line_img = Image.new("L", (width, height), 0)
    line_draw = ImageDraw.Draw(line_img)

    has_polygons = False

    for feature in geojson.get("features", []):
        # Apply tag filter
        if not feature_matches_tags(feature, filter_tags):
            continue

        geom = feature.get("geometry", {})
        geom_type = geom.get("type", "")
        coords = geom.get("coordinates", [])

        if geom_type == "Polygon" and coords:
            has_polygons = True
            polygon_img = _composite_polygon_with_holes(
                polygon_img, coords,
                west, north, lng_range, lat_range, width, height, vertices,
            )

        elif geom_type == "MultiPolygon" and coords:
            has_polygons = True
            for polygon_rings in coords:
                polygon_img = _composite_polygon_with_holes(
                    polygon_img, polygon_rings,
                    west, north, lng_range, lat_range, width, height, vertices,
                )

        elif geom_type == "LineString" and coords:
            line_width = max(1, buffer_px * 2) if buffer_px > 0 else 1
            _draw_clipped_line(
                line_draw, coords, west, north, lng_range, lat_range,
                width, height, line_width, vertices,
            )

        elif geom_type == "MultiLineString" and coords:
            line_width = max(1, buffer_px * 2) if buffer_px > 0 else 1
            for line_coords in coords:
                _draw_clipped_line(
                    line_draw, line_coords, west, north, lng_range, lat_range,
                    width, height, line_width, vertices,
                )

    # Merge polygon and line layers (per-pixel max)
    mask = np.array(ImageChops.lighter(polygon_img, line_img))

    # Apply morphological dilation for polygon buffer
    if buffer_px > 0 and has_polygons:
        struct = ndimage.generate_binary_structure(2, 1)
        mask = ndimage.binary_dilation(
            mask.astype(bool), struct, iterations=buffer_px
        ).astype(np.uint8) * 255

    # Convert 0/255 to 0/1
    return (mask > 0).astype(np.uint8)


def rasterize_lines_per_feature_width(
    geojson: dict,
    width: int,
    height: int,
    bbox_wgs84: tuple[float, float, float, float],
    buffer_px_fn: Callable[[dict], int],
    filter_fn: Callable[[dict], bool] | None = None,
    vertices: bool = False,
) -> np.ndarray:
    """
    Rasterize LineString / MultiLineString features with a per-feature buffer.

    Unlike rasterize_features_to_mask which applies one global buffer to every
    line, this variant calls `buffer_px_fn(feature)` for each feature so that
    e.g. a 4m residential street and a 14m motorway are rendered at different
    pixel widths — which lets the asphalt surface mask match the per-feature
    widths used to generate the road splines.

    Args:
        geojson: GeoJSON FeatureCollection.
        width:   Output raster width in pixels.
        height:  Output raster height in pixels.
        bbox_wgs84: (west, south, east, north) bounding box.
        buffer_px_fn: Callable receiving a feature dict and returning the
            per-feature half-width in pixels. Drawn line width = 2*half+1.
        filter_fn: Optional callable receiving a feature dict and returning
            True if the feature should be drawn. Use this to reproduce the
            road-surface classification logic (so the mask matches the spline).
        vertices: The raster is a vertex grid; see ``vertex_px`` (#684).

    Returns:
        Binary uint8 mask (0 or 1).
    """
    west, south, east, north = bbox_wgs84
    lng_range = east - west
    lat_range = north - south
    if lng_range <= 0 or lat_range <= 0:
        return np.zeros((height, width), dtype=np.uint8)

    line_img = Image.new("L", (width, height), 0)
    line_draw = ImageDraw.Draw(line_img)

    for feature in geojson.get("features", []):
        if filter_fn is not None and not filter_fn(feature):
            continue

        geom = feature.get("geometry", {})
        geom_type = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if not coords:
            continue

        half = max(0, int(buffer_px_fn(feature)))
        line_width = max(1, half * 2 + 1)

        if geom_type == "LineString":
            _draw_clipped_line(
                line_draw, coords, west, north, lng_range, lat_range,
                width, height, line_width, vertices,
            )
        elif geom_type == "MultiLineString":
            for line_coords in coords:
                _draw_clipped_line(
                    line_draw, line_coords, west, north, lng_range, lat_range,
                    width, height, line_width, vertices,
                )

    return (np.array(line_img) > 0).astype(np.uint8)


def rasterize_lines_coverage(
    geojson: dict,
    width: int,
    height: int,
    bbox_wgs84: tuple[float, float, float, float],
    half_width_px_fn: Callable[[dict], float],
    margin_px: float = 0.0,
    filter_fn: Callable[[dict], bool] | None = None,
    min_edge_px: float = 0.0,
    vertices: bool = False,
) -> np.ndarray:
    """Paint weight of LineString / MultiLineString features by exact cover
    (#464): each cell gets ``clip(half + margin - d + 0.5, 0, 1)``, where
    ``d`` is the distance in cells from the cell centre to the feature's
    real centre line and ``half`` is ``half_width_px_fn(feature)`` (float).

    ``rasterize_lines_per_feature_width`` draws each segment of a line on
    its own, on whole-pixel vertices, at a whole number of cells: a road's
    paint came out 6 to 8.25 m wide for a 6 m road depending on its angle,
    its edges stepped by a cell, and a densified line cracked at its joins.
    Here the 50 % edge runs straight, ``margin`` outside the built edge, at
    any angle, and the paint ramps over one cell across it. Where features
    overlap a cell takes the strongest.

    ``min_edge_px`` keeps the 50 % edge at least that far from the centre
    line. A cell centre can lie half a cell off the line, so 1.0 is the
    least that puts full weight on every cross-section: a road narrower
    than a cell is otherwise only blended in (owner, 2026-12-13: a trail
    gets a minimum width and full dirt).

    ``vertices``: the raster is a vertex grid, each sample measured from its
    vertex rather than a face's centre (``vertex_px``, #684).

    Returns float32 weights in [0, 1].
    """
    out = np.zeros((height, width), dtype=np.float32)
    west, south, east, north = bbox_wgs84
    if east <= west or north <= south:
        return out
    if vertices:
        sx = (width - 1) / (east - west) if width > 1 else 0.0
        sy = (height - 1) / (north - south) if height > 1 else 0.0
        centre = 0.0
    else:
        sx = width / (east - west)
        sy = height / (north - south)
        centre = 0.5

    def lines_of(geom):
        kind = geom.get("type", "")
        coords = geom.get("coordinates") or []
        if kind == "LineString":
            return [coords]
        if kind == "MultiLineString":
            return list(coords)
        return []

    for feature in geojson.get("features", []):
        if filter_fn is not None and not filter_fn(feature):
            continue
        half = float(half_width_px_fn(feature))
        if half <= 0:
            continue
        # The 50 % edge, then weight is 0 half a cell beyond it.
        reach = max(half + margin_px, min_edge_px) + 0.5
        for line in lines_of(feature.get("geometry") or {}):
            pts = np.array(
                [(float(c[0]), float(c[1])) for c in line
                 if isinstance(c, (list, tuple)) and len(c) >= 2],
                dtype=np.float64,
            )
            if len(pts) < 2:
                continue
            px = (pts[:, 0] - west) * sx
            py = (north - pts[:, 1]) * sy
            for x0, y0, x1, y1 in zip(px[:-1], py[:-1], px[1:], py[1:]):
                c0 = max(0, int(math.floor(min(x0, x1) - reach)))
                c1 = min(width, int(math.ceil(max(x0, x1) + reach)) + 1)
                r0 = max(0, int(math.floor(min(y0, y1) - reach)))
                r1 = min(height, int(math.ceil(max(y0, y1) + reach)) + 1)
                if c0 >= c1 or r0 >= r1:
                    continue
                cx = np.arange(c0, c1, dtype=np.float64) + centre
                cy = np.arange(r0, r1, dtype=np.float64)[:, None] + centre
                dx, dy = x1 - x0, y1 - y0
                L2 = dx * dx + dy * dy
                if L2 > 0:
                    t = np.clip(((cx - x0) * dx + (cy - y0) * dy) / L2, 0.0, 1.0)
                else:
                    t = np.zeros((r1 - r0, c1 - c0))
                d = np.hypot(cx - (x0 + t * dx), cy - (y0 + t * dy))
                wgt = np.clip(reach - d, 0.0, 1.0).astype(np.float32)
                np.maximum(out[r0:r1, c0:c1], wgt, out=out[r0:r1, c0:c1])
    return out


def _composite_polygon_with_holes(
    accumulator: Image.Image,
    rings: list,
    west: float,
    north: float,
    lng_range: float,
    lat_range: float,
    width: int,
    height: int,
    vertices: bool = False,
) -> Image.Image:
    """
    Render one Polygon (list of rings) and OR-composite it into the accumulator.

    `rings[0]` is the exterior (drawn with fill=255), `rings[1..]` are interior
    holes (drawn with fill=0). The temporary image is then merged via
    ImageChops.lighter so the holes only mask this polygon's own exterior —
    they cannot erase pixels contributed by previously-drawn polygons.
    """
    if not rings:
        return accumulator
    from services.utils.pil_offload import draw_polygon

    rings_px = [
        _coords_to_pixels(
            ring, west, north, lng_range, lat_range, width, height, vertices,
        )
        for ring in rings
    ]
    exterior = rings_px[0]
    if len(exterior) < 3:
        return accumulator  # holes alone paint nothing
    # #739: draw on a canvas the size of the polygon's own box, not of the
    # whole map, and merge only that box. A full-size canvas and merge per
    # polygon made the cost polygons x map pixels: about 20 000 crop fields on
    # a 32 km map, each 268 MB twice, ran for hours. The pixels are integers,
    # so the shifted drawing is the same drawing; the box has a pixel of slack.
    xs = [p[0] for p in exterior]
    ys = [p[1] for p in exterior]
    x0, y0 = max(0, min(xs) - 1), max(0, min(ys) - 1)
    x1, y1 = min(width, max(xs) + 2), min(height, max(ys) + 2)
    if x0 >= x1 or y0 >= y1:
        return accumulator  # wholly off the map
    feature_img = Image.new("L", (x1 - x0, y1 - y0), 0)
    for i, pixels in enumerate(rings_px):
        if len(pixels) >= 3:
            fill = 255 if i == 0 else 0
            # A huge ring (a whole Vänern, #318) is drawn in a child process,
            # or it holds the GIL for seconds (#418).
            shifted = [(px - x0, py - y0) for px, py in pixels]
            feature_img = draw_polygon(feature_img, shifted, fill)
    box = (x0, y0, x1, y1)
    accumulator.paste(ImageChops.lighter(accumulator.crop(box), feature_img), box)
    return accumulator


def _coords_to_pixels_unclamped(
    coords: list,
    west: float,
    north: float,
    lng_range: float,
    lat_range: float,
    width: int,
    height: int,
    vertices: bool = False,
) -> list[tuple[float, float]]:
    """Geographic coordinates to *unclamped* float pixel coordinates.

    Companion to ``_coords_to_pixels``; keeps vertices outside the raster where
    they actually are, so ``_clip_polyline`` can cut the line at the map border
    rather than folding it onto the border. See ``_clip_polyline``.
    """
    pixels = []
    for coord in coords:
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            lng, lat = float(coord[0]), float(coord[1])
            if vertices:
                pixels.append(vertex_px(
                    lng, lat, west, north, lng_range, lat_range, width, height,
                ))
            else:
                pixels.append((
                    (lng - west) / lng_range * width,
                    (north - lat) / lat_range * height,
                ))
    return pixels


def _clip_segment(
    x0: float, y0: float, x1: float, y1: float,
    xmax: float, ymax: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky clip of one segment to the box [0, xmax] x [0, ymax].

    Returns the clipped endpoints, or None when the segment misses the box.
    """
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0), (dx, xmax - x0), (-dy, y0), (dy, ymax - y0)):
        if pp == 0:
            if qq < 0:
                return None          # parallel to this edge and outside it
            continue
        t = qq / pp
        if pp < 0:
            if t > t1:
                return None
            if t > t0:
                t0 = t
        else:
            if t < t0:
                return None
            if t < t1:
                t1 = t
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _clip_polyline(
    pixels: list[tuple[float, float]],
    width: int,
    height: int,
    vertices: bool = False,
) -> list[list[tuple[int, int]]]:
    """Split a polyline into the pieces that lie inside the raster.

    Clamping out-of-range vertices onto the raster edge is wrong for a
    line (and, it turned out, for a polygon too; see ``_coords_to_pixels``): a
    road that leaves the map and runs two kilometres past it has every outside
    vertex collapsed onto the border, and ImageDraw then joins them into a
    solid road drawn *along* the map edge. On a generated Swedish map that
    produced a single contiguous 1147 px (2.3 km) run of full-value gravel
    across the top edge of ``surface_gravel.png``, and similar rings on the
    other three edges of every map (found while verifying the #202 fix).

    Clipping instead of clamping drops the outside portion entirely and keeps
    the crossing point exact, so a road that merely passes through the corner
    of the map paints only the part that is really there.

    ``vertices``: the points are vertex-grid samples (``vertex_px``), on
    ``[0, width - 1]``, and go to the nearest one. Otherwise they are face-grid
    positions on ``[0, width]`` and go to the face they lie in, ``floor`` as
    the polygons do (``_coords_to_pixels``). Rounding them instead put every
    painted line half a face east and south of the polygons on the same
    masks, and clipping at ``width - 1`` moved the last face's points back a
    whole face onto the one before it.

    Returns a list of polylines, each with >= 2 integer points.
    """
    if len(pixels) < 2:
        return []
    if vertices:
        xmax, ymax = float(width - 1), float(height - 1)

        def to_px(x: float, y: float) -> tuple[int, int]:
            return (int(round(x)), int(round(y)))
    else:
        xmax, ymax = float(width), float(height)

        def to_px(x: float, y: float) -> tuple[int, int]:
            return (min(math.floor(x), width - 1), min(math.floor(y), height - 1))
    runs: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for (x0, y0), (x1, y1) in zip(pixels, pixels[1:]):
        clipped = _clip_segment(x0, y0, x1, y1, xmax, ymax)
        if clipped is None:
            if len(current) >= 2:
                runs.append(current)
            current = []
            continue
        cx0, cy0, cx1, cy1 = clipped
        a = to_px(cx0, cy0)
        b = to_px(cx1, cy1)
        if not current:
            current = [a, b]
        elif current[-1] == a:
            current.append(b)
        else:
            # The previous segment was cut short: this one re-enters elsewhere.
            if len(current) >= 2:
                runs.append(current)
            current = [a, b]
    if len(current) >= 2:
        runs.append(current)
    return runs


def _draw_clipped_line(
    draw,
    coords: list,
    west: float,
    north: float,
    lng_range: float,
    lat_range: float,
    width: int,
    height: int,
    line_width: int,
    vertices: bool = False,
) -> None:
    """Project, clip to the raster, and draw a LineString's inside portions."""
    pixels = _coords_to_pixels_unclamped(
        coords, west, north, lng_range, lat_range, width, height, vertices,
    )
    for run in _clip_polyline(pixels, width, height, vertices):
        draw.line(run, fill=255, width=line_width)


def _coords_to_pixels(
    coords: list,
    west: float,
    north: float,
    lng_range: float,
    lat_range: float,
    width: int,
    height: int,
    vertices: bool = False,
) -> list[tuple[int, int]]:
    """Convert geographic coordinates to pixel coordinates, *not* clamped.

    A vertex outside the raster keeps its real (floored) position, and
    ImageDraw clips the fill at the image edge. Clamping it onto the border
    instead folded every stretch of outline that runs outside the map onto
    the edge row, and ImageDraw painted that folded sliver: a lake assembled
    whole (#318) whose shore runs on past the map filled the land part of the
    edge row, and the lake pass carved that row down to the lake bed. On a
    Hedmarken map (Mjøsa) that was a step of up to 34 m along two map edges.
    Inside the raster ``floor`` equals the ``int`` truncation used before, so
    every in-range vertex lands on the same pixel as it always did.

    ``vertices``: on a vertex grid a corner goes to its nearest sample
    (``vertex_px``, #684); on a face grid to the face it lies in.
    """
    pixels = []
    for coord in coords:
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            lng, lat = float(coord[0]), float(coord[1])
            if vertices:
                fx, fy = vertex_px(lng, lat, west, north, lng_range, lat_range, width, height)
                pixels.append((int(round(fx)), int(round(fy))))
                continue
            px = math.floor((lng - west) / lng_range * width)
            py = math.floor((north - lat) / lat_range * height)
            pixels.append((px, py))
    return pixels
