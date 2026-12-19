"""colour_overlay.png: colours painted over the surfaces' in the colour map (#630).

The terrain's colour map (services.colour_map, #448) has one colour per
surface. Two places that share a surface share its colour, so a golf course's
lawn (Grass_01, the lawn of every garden) could not be told from the grass
round it. The overlay says where a place has a colour of its own, without a
surface of its own: an 8-bit RGBA picture on the surface masks' grid, row 0
north. RGB is the colour (sRGB), alpha how much of it replaces the surfaces'
colour there, straight (not premultiplied). Alpha already holds the weight of
the surface the colour belongs to (the lawn's on a fairway, the sand's in a
bunker), so a road, a building's gravel bed or a wood on the course keeps its
own colour.

A colour map with the overlay, per pixel, ``a`` = alpha / 255::

    colour = surfaces * (1 - a) + overlay_rgb * a
    out    = colour * (1 + (variation - 1) * (1 - a * (1 - noise_scale)))

so at full alpha only ``noise_scale`` of the soft variation is left. The
generator's own ``colour_map.png`` is painted this way; an importer that
paints the supertexture from the surface layers itself does the same with
``colour_overlay`` from the import manifest. The colour of the pixels just
outside a painted place is the nearest painted colour, so a plain bilinear
read of the four channels does not darken the edge. Optional: without a
place that has a colour of its own no file is written, and an importer that
does not know it leaves the surfaces' colours.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

COLOUR_OVERLAY_FILE = "colour_overlay.png"
# Pixels outside a painted place that carry its colour at alpha 0.
BLEED_PX = 2


def build_colour_overlay(
    parts: Sequence[tuple[np.ndarray, tuple[int, int, int], np.ndarray]],
) -> Optional[np.ndarray]:
    """The overlay as uint8 (H, W, 4), or None when nothing is painted.

    ``parts``: (where, colour, weight) in priority order; ``where`` is a bool
    raster, ``weight`` the uint8 mask of the surface the colour belongs to. A
    pixel takes the first part that covers it.
    """
    rgba = None
    taken = None
    for where, colour, weight in parts:
        if rgba is None:
            rgba = np.zeros(where.shape + (4,), dtype=np.uint8)
            taken = np.zeros(where.shape, dtype=bool)
        mine = where & ~taken
        taken |= where
        rgba[mine, :3] = colour
        rgba[mine, 3] = weight[mine]
    if rgba is None or not rgba[..., 3].any():
        return None
    # A covered pixel whose surface has no weight there is not painted.
    rgba[rgba[..., 3] == 0, :3] = 0
    return _bleed(rgba)


def _bleed(rgba: np.ndarray) -> np.ndarray:
    """Give the unpainted pixels next to a painted one its colour, alpha 0."""
    rows, cols = np.nonzero(rgba[..., 3])
    h, w = rgba.shape[:2]
    r0, r1 = max(rows.min() - BLEED_PX, 0), min(rows.max() + BLEED_PX + 1, h)
    c0, c1 = max(cols.min() - BLEED_PX, 0), min(cols.max() + BLEED_PX + 1, w)
    box = rgba[r0:r1, c0:c1]
    filled = box[..., 3] > 0
    for _ in range(BLEED_PX):
        padded = np.pad(box[..., :3], ((1, 1), (1, 1), (0, 0)))
        known = np.pad(filled, 1)
        grown = filled.copy()
        for dr, dc in ((0, 1), (2, 1), (1, 0), (1, 2)):
            src = padded[dr:dr + box.shape[0], dc:dc + box.shape[1]]
            take = known[dr:dr + box.shape[0], dc:dc + box.shape[1]] & ~grown
            box[take, :3] = src[take]
            grown |= take
        filled = grown
    return rgba


def write_colour_overlay(rgba: np.ndarray, output_dir: Path, noise_scale: float) -> dict:
    """Write ``colour_overlay.png``; what was written, for the import manifest."""
    path = Path(output_dir) / COLOUR_OVERLAY_FILE
    # uint8 (H, W, 4) -> "RGBA", no `mode=` (removed in Pillow 13).
    Image.fromarray(rgba).save(str(path), optimize=True)
    h, w = rgba.shape[:2]
    painted = int((rgba[..., 3] > 0).sum())
    logger.info(f"Wrote {COLOUR_OVERLAY_FILE}: {w} x {h}, {painted} px painted")
    return {
        "file": COLOUR_OVERLAY_FILE,
        "dimensions": {"x": w, "z": h},
        "noise_scale": noise_scale,
        "painted_px": painted,
    }
