"""
The satellite texture registers with the surface masks at the map edges (#423).

The Terrain Tool stretches ``satellite_map.png`` over the whole terrain, and the
terrain is the drawn extent *plus* the snap-up margin. Up to v1.37.0 the warp
targeted the drawn extent only, so the image was scaled about the map centre:
right in the middle, off by the full margin at the edges (28 m on the Karlstad
map). A test that only looks at the centre cannot see that.

So: put known markers near all four corners (and the centre) through the two
real paths — the WGS84 satellite image through step 7b's warp, the same
polygons through the mask rasteriser step 5 uses — and require the two
centroids to agree within one mask pixel everywhere. The control test runs the
pre-fix destination (the drawn extent) through the same measurement and
requires it to fail, so the measurement is known to see the bug.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

pytest.importorskip("pyproj")
pytest.importorskip("rasterio")

from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.heightmap_generator import project_features_to_terrain  # noqa: E402
from services.map_generator import warp_satellite_to_terrain  # noqa: E402
from services.satellite_service import (  # noqa: E402
    compute_satellite_target_dims,
    reproject_satellite_to_terrain_crs,
)
from services.surface_mask_generator import _rasterize_polygons  # noqa: E402

CELL_M = 4.0
# Per side. The real snap margin is up to ~127 m; large enough here that the
# pre-fix error at the edges is many mask pixels.
MARGIN_M = 100.0
MARKER_HALF_M = 10.0
# Where the markers sit, as fractions of the terrain rectangle. The corner
# ones are inside the drawn extent, close to its edges, where the scale error
# of the old warp is largest.
MARKER_FRACTIONS = [
    (0.10, 0.10), (0.90, 0.10), (0.10, 0.90), (0.90, 0.90), (0.50, 0.50),
]
SAT_FETCH_PX_PER_M = 1.5


def _transformer() -> CoordinateTransformer:
    # ~1.2 x 0.9 km near Karlstad, in SWEREF 99 TM like the real map.
    bbox = {"west": 13.48, "south": 59.40, "east": 13.50, "north": 59.408}
    t = CoordinateTransformer(bbox, "EPSG:3006")
    assert t._use_pyproj
    w = math.ceil((t._projected_width + 2 * MARGIN_M) / CELL_M) * CELL_M
    d = math.ceil((t._projected_depth + 2 * MARGIN_M) / CELL_M) * CELL_M
    t.set_terrain_size((w, d))
    return t


def _marker_polygons_wgs84(t: CoordinateTransformer) -> list[list[tuple[float, float]]]:
    min_x, min_y, max_x, max_y = t.terrain_bounds_projected
    polys = []
    for fx, fy in MARKER_FRACTIONS:
        cx = min_x + fx * (max_x - min_x)
        cy = min_y + fy * (max_y - min_y)
        h = MARKER_HALF_M
        xs = [cx - h, cx + h, cx + h, cx - h, cx - h]
        ys = [cy - h, cy - h, cy + h, cy + h, cy - h]
        lons, lats = t._transformer_to_wgs84.transform(xs, ys)
        polys.append(list(zip(lons, lats)))
    return polys


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    rows, cols = np.nonzero(mask)
    return float(cols.mean()) + 0.5, float(rows.mean()) + 0.5


def _mask_centroids(t, polys, n_x, n_z):
    """Each marker through the mask path of step 5, in face units."""
    out = []
    for poly in polys:
        fc = {"type": "FeatureCollection", "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in poly]]},
        }]}
        projected = project_features_to_terrain(fc, t)
        mask = _rasterize_polygons(projected, t.terrain_bounds_projected, n_x, n_z)
        # Presence first: an empty raster would make every comparison vacuous.
        assert mask.sum() >= 9, "marker missing from the mask raster"
        out.append(_centroid(mask))
    return out


def _source_image(t, polys, path: Path) -> dict:
    """A WGS84 satellite image over the fetch envelope with the markers in white."""
    w, s, e, n = t.wgs84_envelope_of_terrain()
    tw, td = t.terrain_size_m
    src_w = int(tw * SAT_FETCH_PX_PER_M)
    src_h = int(td * SAT_FETCH_PX_PER_M)
    img = Image.new("RGB", (src_w, src_h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    for poly in polys:
        pts = [((lon - w) / (e - w) * src_w, (n - lat) / (n - s) * src_h) for lon, lat in poly]
        draw.polygon(pts, fill=(255, 255, 255))
    img.save(path)
    return {"west": w, "south": s, "east": e, "north": n}


def _satellite_centroids(sat_path: Path, polys, t, n_x, n_z):
    """Each marker in the warped satellite image, converted to face units."""
    arr = np.asarray(Image.open(sat_path).convert("L"))
    sat_h, sat_w = arr.shape
    min_x, min_y, max_x, max_y = t.terrain_bounds_projected
    out = []
    for (fx, fy) in MARKER_FRACTIONS:
        # Look in a window around where the marker should be, wide enough to
        # also catch it where the pre-fix warp put it.
        cx, cy = fx * sat_w, (1 - fy) * sat_h
        r = int(0.15 * max(sat_w, sat_h))
        x0, x1 = max(0, int(cx) - r), min(sat_w, int(cx) + r)
        y0, y1 = max(0, int(cy) - r), min(sat_h, int(cy) + r)
        blob = arr[y0:y1, x0:x1] > 128
        assert blob.sum() >= 9, "marker missing from the satellite image"
        bx, by = _centroid(blob)
        out.append(((x0 + bx) * n_x / sat_w, (y0 + by) * n_z / sat_h))
    return out


def _offsets(tmp_path: Path, warp) -> list[float]:
    t = _transformer()
    tw, td = t.terrain_size_m
    n_x, n_z = int(round(tw / CELL_M)), int(round(td / CELL_M))
    polys = _marker_polygons_wgs84(t)

    sat_path = tmp_path / "satellite_map.png"
    fetch_bbox = _source_image(t, polys, sat_path)
    target = compute_satellite_target_dims(n_x + 1, n_z + 1)
    assert warp(sat_path, t, fetch_bbox, "EPSG:3006", target)

    mask_c = _mask_centroids(t, polys, n_x, n_z)
    sat_c = _satellite_centroids(sat_path, polys, t, n_x, n_z)
    return [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(mask_c, sat_c)]


def _warp_to_drawn_extent(sat_path, t, fetch_bbox, crs, target):
    """The pre-#423 destination: the drawn box's projected extent."""
    return reproject_satellite_to_terrain_crs(
        satellite_path=sat_path,
        src_bbox=(fetch_bbox["west"], fetch_bbox["south"],
                  fetch_bbox["east"], fetch_bbox["north"]),
        dst_crs=crs,
        dst_bounds=(t._sw_projected[0], t._sw_projected[1],
                    t._ne_projected[0], t._ne_projected[1]),
        target_size=target,
    )


def test_satellite_registers_with_masks_at_every_edge(tmp_path):
    offsets = _offsets(tmp_path, warp_satellite_to_terrain)
    worst = max(offsets)
    assert worst <= 1.0, (
        f"satellite and mask disagree by up to {worst:.2f} faces "
        f"({worst * CELL_M:.1f} m); per marker: {[round(o, 2) for o in offsets]}"
    )


def test_control_drawn_extent_warp_is_caught(tmp_path):
    """The measurement sees the #423 bug: the old warp is off at the corners,
    right at the centre."""
    offsets = _offsets(tmp_path, _warp_to_drawn_extent)
    corners, centre = offsets[:4], offsets[4]
    assert centre <= 1.0
    assert min(corners) > 3.0, corners
