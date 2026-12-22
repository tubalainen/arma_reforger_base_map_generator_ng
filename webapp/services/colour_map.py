"""The terrain's colour map painted from the surface masks (#448).

Enfusion tints the surfaces' procedural plants and the distant ground with the
terrain's colour map (the "satellite map" Workbench imports into the
supertexture). The vanilla maps paint it as one muted colour per surface; a
satellite photo there renders grass and wheat grey-white, forest-floor plants
blue-grey, and shows the photo's field and lawn outlines in game. So the
package ships ``colour_map.png`` for that import and keeps ``satellite_map.png``
as a reference picture only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image

from config.enfusion import SURFACE_MATERIAL_MAP, surface_colour
from services.utils.tiles import for_row_strips, strip_rows

logger = logging.getLogger(__name__)

COLOUR_MAP_FILE = "colour_map.png"

# Large, soft variation over the flat surface colours (owner, 2026-12-13):
# procedural value noise in world metres, never the photo. The importer
# (core/src/terrain/colour.rs) uses the same octaves, hash and amplitudes.
NOISE = ((160.0, 0.10), (45.0, 0.05))   # (lattice m, brightness amplitude)
TINT = (300.0, 0.04)                     # warm/cool shift


def _hash(ix: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    m = np.uint64(0xFFFFFFFF)
    h = ((ix.astype(np.int64).astype(np.uint64) & m) * np.uint64(0x8DA6B343)) & m
    h ^= ((iz.astype(np.int64).astype(np.uint64) & m) * np.uint64(0xD8163841)) & m
    h ^= (np.uint64(seed) * np.uint64(0xCB1AB31F)) & m
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0x5BD1E995)) & m
    h ^= h >> np.uint64(15)
    return h.astype(np.float64) / 0xFFFFFFFF * 2.0 - 1.0


def value_noise(x: np.ndarray, z: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] at world points (x, z) m, lattice ``cell`` m."""
    fx, fz = x / cell, z / cell
    ix, iz = np.floor(fx), np.floor(fz)
    tx, tz = fx - ix, fz - iz
    tx, tz = tx * tx * (3 - 2 * tx), tz * tz * (3 - 2 * tz)
    ix, iz = ix.astype(np.int64), iz.astype(np.int64)
    h00, h10 = _hash(ix, iz, seed), _hash(ix + 1, iz, seed)
    h01, h11 = _hash(ix, iz + 1, seed), _hash(ix + 1, iz + 1, seed)
    a = h00 + (h10 - h00) * tx
    b = h01 + (h11 - h01) * tx
    return a + (b - a) * tz


def variation(shape: tuple[int, int], cell_size_m: float,
              rows: tuple[int, int] | None = None) -> np.ndarray:
    """Per-pixel RGB factors, shape (H, W, 3), for a raster with row 0 north.

    ``rows`` (r0, r1) gives only those rows of it, the same values (#687).
    """
    h, w = shape
    r0, r1 = (0, h) if rows is None else rows
    x = (np.arange(w, dtype=np.float64) * cell_size_m)[None, :].repeat(r1 - r0, 0)
    z = ((h - 1 - np.arange(r0, r1, dtype=np.float64)) * cell_size_m)[:, None].repeat(w, 1)
    bright = 1.0 + sum(amp * value_noise(x, z, cell, k + 1)
                       for k, (cell, amp) in enumerate(NOISE))
    tint = TINT[1] * value_noise(x, z, TINT[0], 9)
    return np.stack([bright * (1 + tint), bright, bright * (1 - tint)], axis=-1)


def paint_colour_map(masks: Mapping[str, np.ndarray], default_surface: str,
                     cell_size_m: float | None = None,
                     overlay: np.ndarray | None = None,
                     overlay_noise_scale: float = 1.0,
                     chunk_pixels: int = 1 << 20) -> np.ndarray:
    """RGB uint8: each pixel the surfaces' colours weighted by their masks.

    ``masks`` are the uint8 masks a user imports (0-255, the same shape);
    whatever weight they leave below 255 is the default surface's, as Workbench
    fills it. With ``cell_size_m`` the soft procedural variation is applied.
    ``overlay`` (uint8 RGBA, services.colour_overlay, #630) replaces the
    surfaces' colour by its alpha, and leaves ``overlay_noise_scale`` of the
    variation where its alpha is full.
    """
    shape = next(iter(masks.values())).shape if masks else None
    if shape is None:
        raise ValueError("no surface masks to paint")
    # #687: in row strips. Every step is per pixel, and the variation's float64
    # rasters for a whole 10 km map came to ~4 GB.
    out = np.empty(shape + (3,), dtype=np.uint8)
    # Strips whose largest raster (the variation's three float64 factors) is
    # never a file of its own on a large map (#739), side by side.
    chunk_rows = strip_rows(shape[1], 3 * 8, chunk_pixels)

    def paint(r0, r1):
        out[r0:r1] = _paint_rows(
            masks, default_surface, cell_size_m, overlay, overlay_noise_scale,
            shape, r0, r1,
        )

    for_row_strips(shape[0], chunk_rows, paint)
    return out


def _paint_rows(masks, default_surface, cell_size_m, overlay, overlay_noise_scale,
                full_shape, r0, r1) -> np.ndarray:
    shape = (r1 - r0, full_shape[1])
    acc = np.zeros(shape + (3,), dtype=np.float32)
    total = np.zeros(shape, dtype=np.float32)
    for name, mask in masks.items():
        w = mask[r0:r1].astype(np.float32)
        acc += w[..., None] * np.asarray(surface_colour(SURFACE_MATERIAL_MAP[name]), np.float32)
        total += w
    rest = np.clip(255.0 - total, 0.0, None)
    acc += rest[..., None] * np.asarray(
        surface_colour(SURFACE_MATERIAL_MAP[default_surface]), np.float32)
    # Masks overlapping past 255 (should not happen) are normalised, not clipped.
    acc /= np.maximum(total + rest, 1.0)[..., None]
    alpha = None
    if overlay is not None:
        alpha = overlay[r0:r1, :, 3].astype(np.float32) / 255.0
        acc += alpha[..., None] * (overlay[r0:r1, :, :3].astype(np.float32) - acc)
    if cell_size_m is not None:
        factor = variation(full_shape, cell_size_m, rows=(r0, r1))
        if alpha is not None:
            factor = 1.0 + (factor - 1.0) * (
                1.0 - alpha * (1.0 - overlay_noise_scale))[..., None]
        acc *= factor
    return np.clip(np.rint(acc), 0, 255).astype(np.uint8)


def write_colour_map(masks: Mapping[str, np.ndarray], default_surface: str,
                     output_dir: Path, cell_size_m: float,
                     overlay: np.ndarray | None = None,
                     overlay_noise_scale: float = 1.0) -> Path:
    path = Path(output_dir) / COLOUR_MAP_FILE
    Image.fromarray(paint_colour_map(
        masks, default_surface, cell_size_m, overlay, overlay_noise_scale,
    )).save(str(path))
    logger.info(f"Wrote {COLOUR_MAP_FILE} from {len(masks)} surface masks")
    return path
