"""Golf fairways, greens, bunkers and rough from the orthophoto (#671).

OpenStreetMap maps few of a course's parts (Lanna Lodge, SE_59N_15E: 18
holes, 58 ha, one tee, fairway, green and bunker drawn). Since #606 the rest
of the outline is one even lawn. Inside a ``leisure=golf_course`` outline
only, and only where nothing more specific is mapped (the #606 fill), the
orthophoto the map already downloads says which parts are mown:

- **turf** (fairway, tee): the greenest, even ground of the course. Measured
  against the course's own ground, never an absolute colour, so a darker or
  a paler photo gives the same split;
- **green**: turf that is greener still and very even, in small round shapes;
- **bunker**: much brighter than the course and almost neutral;
- **rough**: the rest (darker, patchier, tree shadow), painted like a tagged
  ``golf=rough``.

The result is surfaces (and the #630 overlay colours) only: the photo's
shapes are smoothed to regions here and never drawn into the colour map
(#448). Anything doubtful gives ``None``, and the course stays today's even
lawn: no photo, a satellite mosaic (10 m Sentinel-2) instead of an
orthophoto, a photo with too little contrast (a brown spring course), or a
split that cannot be a golf course.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

logger = logging.getLogger(__name__)

# --- Which photos ----------------------------------------------------------
# Coarser than this (metres per photo pixel) the photo cannot tell a green
# from its fairway. Lantmäteriet's orthophoto ships at 0.16-0.5 m and is
# written at up to SATELLITE_MAX_DIM px (0.72 m/px on a 5.9 km map).
MAX_PHOTO_M_PER_PX = 1.0
# A satellite source whose name holds one of these is a mosaic, not an
# orthophoto (Sentinel-2 at 10 m, upsampled to the output size).
NOT_AN_ORTHOPHOTO = ("sentinel", "eox", "cloudless")

# --- The rule (measured at Lanna Lodge, 2026-12-20) -------------------------
# Greenness: (2G - R - B) / (R + G + B) per 2 m cell, smoothed over this many
# cells (sigma), so one bright tuft does not make turf.
GREEN_SMOOTH_CELLS = 1.5
# Turf is greener than this point between the course's own low and high
# greenness (its 10th and 90th percentile). Lanna: lo 0.03, hi 0.145.
TURF_SPLIT = 0.4
# Local spread of the brightness over 3 x 3 cells (6 m): mown turf is even.
# Lanna: fairway median 5.6, the course fill 7.9, a wood 11.3.
TURF_MAX_SD = 14.0
# A course whose greenness spread is smaller has no turf to find (a dry,
# brown or snowy photo), and one that is not green at all neither.
MIN_GREEN_CONTRAST = 0.03
MIN_TURF_GREENNESS = 0.06
# Regions, not photo texture: open, close, and drop what is smaller.
TURF_OPEN_CELLS = 2
TURF_CLOSE_CELLS = 3
TURF_MIN_M2 = 600.0
# A split outside these shares of the course is not a golf course's: the
# photo is off (shadow, season, a misregistered outline). Fairways, tees and
# greens are a third to a half of a course; a parkland course with few
# trees more.
MIN_TURF_SHARE = 0.10
MAX_TURF_SHARE = 0.85
# Green: turf at least this much greener in G than the course's turf and
# this even (Lanna: G 102 against 91, sd 2.4 against 5.6), in a patch of
# this size (a green is 300-1000 m2).
GREEN_G_RATIO = 1.05
GREEN_MAX_SD = 4.0
GREEN_MIN_M2 = 150.0
GREEN_MAX_M2 = 2000.0
# ... and roundish: its bounding box no longer than this many times its
# width, and at least this share of the box filled.
GREEN_MAX_ASPECT = 2.0
GREEN_MIN_FILL = 0.5
# Bunker: a photo pixel this much brighter than the course's median and this
# neutral ((max - min) / max of RGB). Lanna: L 182 against 82, RGB (183, 186,
# 176). A cell is a bunker where at least this share of its pixels is.
BUNKER_BRIGHTNESS = 1.6
BUNKER_MAX_SATURATION = 0.15
BUNKER_MIN_SHARE = 0.4
# A cart path is bright and neutral too, but a line: one opening step takes
# it out, and a bunker is wider than 6 m. And no bunker is a hectare.
BUNKER_OPEN_CELLS = 1
BUNKER_MIN_M2 = 12.0
BUNKER_MAX_M2 = 2500.0
# A bunker lies in grass: at least this share of a ring this wide round it
# is the course's ground and greener than its 10th percentile.
BUNKER_RIM_CELLS = 2
BUNKER_RIM_GRASS = 0.6


@dataclass
class GolfPhotoClasses:
    """Bool rasters on the surface masks' grid; each inside ``area``."""

    turf: np.ndarray
    green: np.ndarray
    bunker: np.ndarray
    rough: np.ndarray
    stats: dict = field(default_factory=dict)


def photo_is_usable(source: Optional[str], m_per_px: Optional[float]) -> tuple[bool, str]:
    """Whether the satellite image is an orthophoto fine enough to classify."""
    if not source:
        return False, "no satellite image"
    if any(word in source.lower() for word in NOT_AN_ORTHOPHOTO):
        return False, f"not an orthophoto ({source})"
    if m_per_px is None or m_per_px > MAX_PHOTO_M_PER_PX:
        return False, f"photo too coarse ({m_per_px} m/px)"
    return True, "ok"


def photo_cells(
    img: Image.Image, box: tuple[int, int, int, int], grid: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The photo ``img`` over ``box`` (r0, r1, c0, c1 of a ``grid`` (h, w)
    that covers the same rectangle as the photo, row 0 north), per cell:
    mean RGB, the brightness's mean and its mean square; and the photo
    pixels of the box as float (for the bunkers)."""
    r0, r1, c0, c1 = box
    h, w = grid
    sx, sy = img.size[0] / w, img.size[1] / h
    crop = img.crop((
        int(round(c0 * sx)), int(round(r0 * sy)),
        int(round(c1 * sx)), int(round(r1 * sy)),
    )).convert("RGB")
    px = np.asarray(crop, dtype=np.float32)
    bh, bw = r1 - r0, c1 - c0

    def down(arr: np.ndarray) -> np.ndarray:
        return np.asarray(
            Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32), "F")
            .resize((bw, bh), Image.BOX)
        )

    mean = np.stack([down(px[..., i]) for i in range(3)], axis=-1)
    lum = px.mean(axis=-1)
    return mean, down(lum), down(lum * lum), px


def classify_cells(
    mean: np.ndarray,
    lum_m1: np.ndarray,
    lum_m2: np.ndarray,
    px: np.ndarray,
    area: np.ndarray,
    cell_size_m: float,
) -> tuple[Optional[dict], dict]:
    """Classify the cells of ``area`` (bool, the shape of ``mean[..., 0]``).
    ``px`` is the photo over the same box at its own resolution. Returns
    ({turf, green, bunker, rough} or None, stats)."""
    cell_m2 = cell_size_m * cell_size_m
    stats: dict = {"area_px": int(area.sum())}
    if stats["area_px"] < TURF_MIN_M2 / cell_m2:
        stats["reason"] = "course too small"
        return None, stats

    r, g, b = mean[..., 0], mean[..., 1], mean[..., 2]
    greenness = (2 * g - r - b) / np.maximum(r + g + b, 1.0)
    smooth = ndimage.gaussian_filter(greenness, GREEN_SMOOTH_CELLS)
    m1 = ndimage.uniform_filter(lum_m1, 3)
    m2 = ndimage.uniform_filter(lum_m2, 3)
    spread = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    lo, hi = np.percentile(smooth[area], [10, 90])
    stats.update(green_lo=round(float(lo), 3), green_hi=round(float(hi), 3))
    if hi < MIN_TURF_GREENNESS or hi - lo < MIN_GREEN_CONTRAST:
        stats["reason"] = "the course is not green enough in the photo"
        return None, stats
    split = lo + TURF_SPLIT * (hi - lo)
    turf = area & (smooth >= split) & (spread <= TURF_MAX_SD)
    turf = ndimage.binary_opening(turf, iterations=TURF_OPEN_CELLS)
    turf = ndimage.binary_closing(turf, iterations=TURF_CLOSE_CELLS) & area
    turf = _keep_sizes(turf, TURF_MIN_M2 / cell_m2, None)

    # Bunkers, from the photo pixels: bright against the course, neutral.
    course_lum = float(np.median(lum_m1[area]))
    pmax = px.max(axis=-1)
    neutral = (pmax - px.min(axis=-1)) <= BUNKER_MAX_SATURATION * np.maximum(pmax, 1.0)
    bright = (px.mean(axis=-1) >= BUNKER_BRIGHTNESS * course_lum) & neutral
    bh, bw = area.shape
    share = np.asarray(
        Image.fromarray(bright.astype(np.float32), "F").resize((bw, bh), Image.BOX)
    )
    bunker = area & (share >= BUNKER_MIN_SHARE)
    bunker = ndimage.binary_opening(bunker, iterations=BUNKER_OPEN_CELLS)
    bunker = _keep_sizes(bunker, BUNKER_MIN_M2 / cell_m2, BUNKER_MAX_M2 / cell_m2) & area
    # The rim is judged on the grass before the bunkers' holes are cut.
    bunker = _set_in_grass(bunker, area & ~bunker & (smooth >= lo))
    turf &= ~bunker

    turf_share = float(turf.sum()) / stats["area_px"]
    stats["turf_share"] = round(turf_share, 3)
    if not MIN_TURF_SHARE <= turf_share <= MAX_TURF_SHARE:
        stats["reason"] = f"turf share {turf_share:.2f} is not a golf course's"
        return None, stats

    # Greens: greener and even, small patches of turf.
    green = np.zeros_like(turf)
    if turf.any():
        turf_g = float(np.median(g[turf]))
        green = turf & (g >= GREEN_G_RATIO * turf_g) & (spread <= GREEN_MAX_SD)
        green = ndimage.binary_opening(green, iterations=1)
        green = _keep_sizes(green, GREEN_MIN_M2 / cell_m2, GREEN_MAX_M2 / cell_m2)
        green = _keep_round(green)
        # The opening ate the edge; give it back where it is turf.
        green = ndimage.binary_dilation(green, iterations=1) & turf

    rough = area & ~turf & ~bunker
    stats.update(
        turf_px=int((turf & ~green).sum()), green_px=int(green.sum()),
        bunker_px=int(bunker.sum()), rough_px=int(rough.sum()),
        greens=int(ndimage.label(green)[1]), bunkers=int(ndimage.label(bunker)[1]),
    )
    return {"turf": turf & ~green, "green": green, "bunker": bunker, "rough": rough}, stats


def _set_in_grass(bunker: np.ndarray, grass: np.ndarray) -> np.ndarray:
    """The bunkers whose rim is mostly the course's grass (turf or rough):
    a gravel yard, a car park's edge or a light roof by the clubhouse is
    bright and neutral too, but it lies by a road or a building."""
    labels, n = ndimage.label(bunker)
    keep = np.zeros_like(bunker)
    for label, sl in enumerate(ndimage.find_objects(labels), start=1):
        r0, c0 = max(sl[0].start - BUNKER_RIM_CELLS, 0), max(sl[1].start - BUNKER_RIM_CELLS, 0)
        win = (slice(r0, sl[0].stop + BUNKER_RIM_CELLS), slice(c0, sl[1].stop + BUNKER_RIM_CELLS))
        mine = labels[win] == label
        rim = ndimage.binary_dilation(mine, iterations=BUNKER_RIM_CELLS) & ~mine
        if rim.any() and grass[win][rim].mean() >= BUNKER_RIM_GRASS:
            keep[win] |= mine
    return keep


def _keep_round(binary: np.ndarray) -> np.ndarray:
    """The parts of ``binary`` that are roundish: a green is, a mown stripe
    down a fairway (Kvarntorp) is not."""
    labels, n = ndimage.label(binary)
    keep = np.zeros_like(binary)
    for label, sl in enumerate(ndimage.find_objects(labels), start=1):
        mine = labels[sl] == label
        rows, cols = mine.shape
        if (max(rows, cols) <= GREEN_MAX_ASPECT * min(rows, cols)
                and mine.mean() >= GREEN_MIN_FILL):
            keep[sl] |= mine
    return keep


def _keep_sizes(binary: np.ndarray, min_px: float, max_px: Optional[float]) -> np.ndarray:
    """The connected parts of ``binary`` of ``min_px`` to ``max_px`` cells."""
    labels, n = ndimage.label(binary)
    if n == 0:
        return binary
    sizes = np.asarray(ndimage.sum(binary, labels, range(1, n + 1)))
    keep = sizes >= min_px
    if max_px is not None:
        keep &= sizes <= max_px
    return np.isin(labels, 1 + np.nonzero(keep)[0])


def classify_golf_from_photo(
    photo_path: Optional[Path],
    area: np.ndarray,
    cell_size_m: float,
    pad_cells: int = 4,
) -> tuple[Optional[GolfPhotoClasses], dict]:
    """Classify ``area`` (bool, the surface masks' grid: the golf ground
    nothing more specific claims) from the photo at ``photo_path``, which
    covers the same rectangle as that grid. Each course (a connected part of
    ``area``, gaps of a road or a wood bridged) is measured against its own
    ground, and one that does not hold up stays lawn. ``(None, stats)`` when
    no course was classified; ``stats["reason"]`` says why."""
    if photo_path is None or not Path(photo_path).exists():
        return None, {"reason": "no photo"}
    if not area.any():
        return None, {"reason": "no golf ground"}
    h, w = area.shape
    bridge = max(int(round(50.0 / cell_size_m)), 1)
    courses, n = ndimage.label(ndimage.binary_dilation(area, iterations=bridge))
    parts = {k: np.zeros((h, w), dtype=bool) for k in ("turf", "green", "bunker", "rough")}
    stats: dict = {"courses": n, "classified": 0, "skipped": []}
    with Image.open(Path(photo_path)) as img:
        for label, sl in enumerate(ndimage.find_objects(courses), start=1):
            mine = area & (courses == label)
            r0 = max(sl[0].start - pad_cells, 0)
            r1 = min(sl[0].stop + pad_cells, h)
            c0 = max(sl[1].start - pad_cells, 0)
            c1 = min(sl[1].stop + pad_cells, w)
            mean, lum_m1, lum_m2, px = photo_cells(img, (r0, r1, c0, c1), (h, w))
            found, one = classify_cells(
                mean, lum_m1, lum_m2, px, mine[r0:r1, c0:c1], cell_size_m,
            )
            del px
            if found is None:
                stats["skipped"].append(one.get("reason", "?"))
                continue
            stats["classified"] += 1
            for k in parts:
                parts[k][r0:r1, c0:c1] |= found[k]
    if not stats["classified"]:
        stats["reason"] = "; ".join(stats["skipped"]) or "nothing classified"
        return None, stats
    for k in parts:
        stats[f"{k}_px"] = int(parts[k].sum())
    return GolfPhotoClasses(**parts, stats=stats), stats
