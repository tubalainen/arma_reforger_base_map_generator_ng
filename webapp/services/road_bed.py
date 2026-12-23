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

1. The bed's height along a road is the natural ground on its centre line,
   smoothed along that road and no other. Roads share a height only where
   they share a point of the network (a junction), and there the more
   important road sets it. Two roads that merely pass close to each other -
   a switchback's two legs, a driveway below a main road on a slope - keep
   their own heights. (The first version smoothed over everything within
   20 m in plan, and on a hillside town moved centre lines by up to 10 m.)
2. The ground beside the road takes the height of the nearest point of the
   centre line, so the bed is level across the road, on bends too.
3. It does so across the road as built (``config.roads.ROAD_PREFAB_GEOMETRY``,
   not the OSM width) plus a margin, and blends back to the natural ground
   over a shoulder. Where two roads overlap, the more important one has the
   ground; of two of one class, the nearer one.

The spline is not given a height here. It reads its heights from the finished
heightmap afterwards (``CoordinateTransformer.transform_points``), so there
is one source for both and they cannot drift apart through the plot levelling,
the datum shift or the 16-bit encoding that follow.

Left alone, on purpose: water and its banks (the water step has already
carved them, and a bed across a stream would be a dam: except across a small
stream, where a pipe takes the water, ``open_mask``, #336), ways tagged as a
bridge or a tunnel (a bed there would be an embankment across the valley or a
trench through the hill), and the ground of a building that the bed would
undermine or whose plot has to be levelled (``build_road_bed``'s
``building_masks``). A road still dips into a river it crosses (a ford, or a
bridge, which is its own piece of work).

Ditches (#332). A road the classifier stamped ``ROAD_DITCH_PROP`` (a rural
road on a Nordic map) gets a ditch on each side, cut into the terrain before
any bed is laid (``_cut_ditches``). The ditch takes the place of that road's
shoulder; every other road's bed is laid over it as usual, so a crossing road
or a driveway fills it. No ditch in water and its banks, on a building's
apron, on ``no_ditch_mask`` (urban land, near buildings), across a slope too
steep for one, or past the end of a road; it fades out towards each.
"""

from __future__ import annotations

import logging
import math
import zlib
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from scipy.spatial import cKDTree

from config.roads import (
    ROAD_BED_JUNCTION_BLEND_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_CROSSING_EVERY_M,
    ROAD_DITCH_CROSSING_RAMP_M,
    ROAD_DITCH_CROSSING_WIDTH_M,
    ROAD_DITCH_DEPTH_M,
    ROAD_DITCH_DEPTH_RANGE_M,
    ROAD_DITCH_DEPTH_SMOOTH_M,
    ROAD_DITCH_FADE_M,
    ROAD_DITCH_GRADE_CUT_M,
    ROAD_DITCH_GRADE_FULL,
    ROAD_DITCH_GRADE_SHALLOW,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_MIN_CUT_M,
    ROAD_DITCH_OUTER_M,
    ROAD_DITCH_PROP,
    ROAD_KIND_FOOT_CYCLE,
    ROAD_KIND_PROP,
    ROAD_DITCH_RELIEF_CAP_M,
    ROAD_DITCH_RELIEF_GAIN,
    ROAD_DITCH_RELIEF_RINGS_M,
    ROAD_DITCH_SLOPE_FULL,
    ROAD_DITCH_SLOPE_NONE,
    ROAD_DITCH_WOBBLE_M,
    ROAD_DITCH_WOBBLE_WAVE_M,
    AEROWAY_BED_PROFILE_SIGMA_M,
    AEROWAY_JUNCTION_BLEND_M,
    AEROWAY_ROAD_CLASSES,
    ROAD_BED_MARGIN_M,
    ROAD_BED_PROFILE_SIGMA_M,
    ROAD_CLASS_RANK,
    ROAD_BED_SHOULDER_M,
    ROAD_BED_WATER_FEATHER_M,
    ROAD_STREET_CLASSES,
    ROAD_SURFACE_PROP,
)
from config.railways import (
    RAIL_CROSSING_BLEND_M,
    RAIL_BED_MARGIN_M,
    RAIL_BED_PROFILE_SIGMA_M,
    RAIL_BED_SIDE_SLOPE,
    RAIL_BED_SLOPE_REACH_M,
    RAIL_BED_WIDTH_PROP,
    RAIL_KIND_BED,
    RAIL_KIND_LINE,
)
from services import rail_bed
from services.quay_roads import raise_quay_ways
from services.road_topology import road_rank
from services.utils.rasterize import _clip_polyline
from services.utils.terrain_surface import sample_surface_local
from services.utils.tiles import map_tiles, true_cells

logger = logging.getLogger(__name__)

# A stretch of road with less than this share of its smoothing kernel on dry
# ground inside the terrain has no height of its own (the middle of a causeway).
_MIN_SUPPORT = 0.05
_LEAST_IMPORTANT_RANK = max(ROAD_CLASS_RANK.values())
# A railway (#355) ranks above every road: where a road crosses it on the
# level, the road is brought to the track's height, never the other way. A
# running line ranks above its yard track.
_RAIL_LEVEL = _LEAST_IMPORTANT_RANK - min(ROAD_CLASS_RANK.values()) + 2
# Rows of the raster handled at a time when the ground is given its height.
_BAND_ROWS = 1024


def _is_structure(props: dict) -> bool:
    """A way on a bridge or in a tunnel: not on the ground."""
    for key in ("bridge", "tunnel"):
        value = props.get(key)
        if value not in (None, "", "no", False):
            return True
    return False


def _is_ford_way(props: dict) -> bool:
    """A way that goes through a small stream as a ford (#628, #668)."""
    from services.stream_crossings import FORD_HIGHWAYS

    return props.get("highway") in FORD_HIGHWAYS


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


def _rail_width_m(feature: dict) -> Optional[float]:
    """Top width of the bed of a railway piece (``railways.bed_features``),
    ``None`` for a road."""
    value = (feature.get("properties") or {}).get(RAIL_BED_WIDTH_PROP)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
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
        runs = _clip_polyline(
            list(zip(px.tolist(), py.tolist())), cols, rows, vertices=True,
        )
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


def _whole_cells(runs) -> list:
    """``runs`` with every coordinate cut to a whole number toward zero,
    which is what ImageDraw does with a line's and an ellipse's coordinates
    before it draws. ``(points, top row, bottom row)`` per run."""
    out = []
    for run in runs:
        pts = [(math.trunc(x), math.trunc(y)) for x, y in run]
        if pts:
            ys = [y for _, y in pts]
            out.append((pts, min(ys), max(ys)))
    return out


def _disc_boxes(runs, width: int) -> list:
    """The vertex discs ``_draw`` closes a wide line's bends with, as whole
    cells: ``(x0, y0, x1, y1)`` per vertex of each run of ``runs`` (their
    coordinates as given, not cut)."""
    radius = (width - 1) / 2.0
    return [
        [(math.trunc(x - radius), math.trunc(y - radius), math.trunc(x + radius), math.trunc(y + radius))
         for x, y in run]
        for run in runs
    ]


class _BandDrawing:
    """``_draw(shape, lines, width)`` a band of rows at a time.

    One road class's lines were drawn into an image of the whole map, which
    was then compared, combined and searched whole, once per class and once
    more for every time the bed is laid again round buildings: on a 32 km
    map each of those is a 268 MB pass, and from 8 km up each temporary is a
    file (#739). A band's image holds the band's rows only.

    The pixels are the whole image's: ImageDraw cuts a coordinate to a whole
    number before it draws, so cutting it the same way first and then moving
    it up by the band's top row (a whole number) draws the same cells
    (tests/test_road_bed_bands.py compares the two).

    Only the columns the band's lines can reach are handed out
    (``window``): a class of a few roads crosses a band in a few places, and
    every pass over the band after the drawing (the water's fade, the
    search for the cells) is then over those columns only. The image itself
    is still drawn full width, at the lines' own columns: ImageDraw fills a
    wide line's edges in single precision from the column itself, so a line
    moved sideways is not sure to colour the same cells, as one moved up or
    down is.
    """

    def __init__(self, cols: int, lines, width: int):
        self.cols = int(cols)
        self.width = int(width)
        self._runs = []
        reach = self.width + 2
        for _, runs in lines:
            runs = list(runs)
            boxes = _disc_boxes(runs, self.width) if self.width > 2 else [None] * len(runs)
            for (pts, top, bottom), discs in zip(_whole_cells(runs), boxes):
                xs = [x for x, _ in pts]
                self._runs.append(
                    (pts, discs, top - reach, bottom + reach, min(xs) - reach, max(xs) + reach)
                )

    def window(self, top: int, bottom: int):
        """The cells of rows ``top``..``bottom`` on a line, as ``(cells,
        left)``: a boolean array of those rows and of the columns from
        ``left`` on that a line of the band can reach (every cell on a line
        is in it). None when no line comes near the rows."""
        hit = [run for run in self._runs if run[3] >= top and run[2] < bottom]
        if not hit:
            return None
        left = max(0, min(run[4] for run in hit))
        right = min(self.cols, max(run[5] for run in hit) + 1)
        if right <= left:
            return None
        image = Image.new("L", (self.cols, bottom - top), 0)
        draw = ImageDraw.Draw(image)
        for pts, discs, _, _, _, _ in hit:
            draw.line([(x, y - top) for x, y in pts], fill=255, width=self.width)
            if discs is not None:
                for x0, y0, x1, y1 in discs:
                    draw.ellipse((x0, y0 - top, x1, y1 - top), fill=255)
        if left > 0 or right < self.cols:
            image = image.crop((left, 0, right, bottom - top))
        return np.asarray(image) > 0, left


def _cells(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero(mask)`` of a boolean raster, found along the flat array
    (``services.utils.tiles.true_cells``)."""
    return true_cells(mask)


def _band_rows(cols: int) -> int:
    """Rows of the raster handled at a time: ``_BAND_ROWS``, fewer on a wide
    map so that a band's arrays stay under the size from which a large map
    keeps an array in a file (services.big_alloc, 16 MiB)."""
    return max(64, min(_BAND_ROWS, (12 << 20) // max(1, int(cols))))


def _level(feature: dict) -> int:
    """1 for the least important road class, rising with importance."""
    highway = (feature.get("properties") or {}).get("highway")
    return _LEAST_IMPORTANT_RANK - road_rank(highway) + 1


class _Piece:
    """One road of the network, as stations along its centre line."""

    __slots__ = (
        "feature", "level", "width", "street", "ditch", "s", "x", "z", "natural",
        "weight", "profile", "valid", "vertex_s", "rail", "abutment", "beside",
    )


def _smooth_along(height: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """``height`` smoothed along the road with a Gaussian of ``sigma``
    samples, counting only samples with ``weight``. Returns the smoothed
    heights and the share of the kernel that had weight.

    The ends are extended by point reflection, so a road that climbs steadily
    keeps its grade right up to its end, and ends exactly on the ground it
    starts from. ``_smooth_profiles`` calls it once per road: a road split
    at a junction it runs through is smoothed as one (#591), so only a real
    end (a dead end, a side road's end at a junction, the map's edge, the
    water) is reflected.
    """
    n = len(height)
    want = int(math.ceil(4.0 * sigma))
    if n >= 2 and want > n - 1 and weight[0] > 0 and weight[-1] > 0:
        # #390: a piece shorter than its kernel (a 70 m taxiway under a
        # runway's 600 m). Point reflection at both ends, repeated, is a
        # glide: the shape every 2(n-1) samples, raised by twice the rise
        # from end to end. Both ends then still land on their own ground.
        return _smooth_short(height, weight, sigma, want)
    pad = min(n - 1, want)
    if pad < 1:
        return height.copy(), weight.copy()

    def _extend(values, end, odd):
        mirrored = values[1:pad + 1][::-1] if end == 0 else values[-pad - 1:-1][::-1]
        return 2.0 * values[end] - mirrored if odd else mirrored

    h = np.concatenate([
        _extend(height, 0, weight[0] > 0), height, _extend(height, -1, weight[-1] > 0),
    ])
    w = np.concatenate([_extend(weight, 0, False), weight, _extend(weight, -1, False)])
    top = ndimage.gaussian_filter1d(h * w, sigma, mode="nearest")[pad:pad + n]
    support = ndimage.gaussian_filter1d(w, sigma, mode="nearest")[pad:pad + n]
    smoothed = height.copy()
    np.divide(top, support, out=smoothed, where=support > 1e-9)
    return smoothed, support


def _smooth_short(height: np.ndarray, weight: np.ndarray, sigma: float, pad: int):
    """``_smooth_along`` for a piece shorter than ``pad`` samples."""
    n = len(height)
    rise = float(height[-1] - height[0])
    # One period, [start - (n-1), end]: point reflection about the start.
    period_h = np.concatenate([2.0 * height[0] - height[1:][::-1], height[:-1]])
    period_w = np.concatenate([weight[1:][::-1], weight[:-1]])
    span = len(period_h)                    # 2 (n - 1)
    first = -(pad // span + 1)
    count = (n + 2 * pad) // span + 3
    h = np.concatenate([period_h + 2.0 * rise * k for k in range(first, first + count)])
    w = np.tile(period_w, count)
    # Sample i of the piece sits at (n - 1) + i of period 0.
    origin = (-first) * span + (n - 1)
    lo = origin - pad
    h = h[lo:origin + n + pad]
    w = w[lo:origin + n + pad]
    top = ndimage.gaussian_filter1d(h * w, sigma, mode="nearest")[pad:pad + n]
    support = ndimage.gaussian_filter1d(w, sigma, mode="nearest")[pad:pad + n]
    smoothed = height.copy()
    np.divide(top, support, out=smoothed, where=support > 1e-9)
    return smoothed, support


def _end_key(piece: _Piece, end: int) -> tuple[float, float]:
    c = piece.feature["geometry"]["coordinates"][end]
    return (round(float(c[0]), 7), round(float(c[1]), 7))


def _end_heading(piece: _Piece, end: int, reach_m: float = 10.0) -> np.ndarray:
    """Unit vector from the end ``end`` (0 or -1) into the piece, over the
    first ``reach_m`` of it."""
    length = float(piece.s[-1])
    at = min(reach_m, length)
    if end == 0:
        x0, z0 = piece.x[0], piece.z[0]
        x1, z1 = np.interp(at, piece.s, piece.x), np.interp(at, piece.s, piece.z)
    else:
        x0, z0 = piece.x[-1], piece.z[-1]
        x1 = np.interp(length - at, piece.s, piece.x)
        z1 = np.interp(length - at, piece.s, piece.z)
    v = np.array([x1 - x0, z1 - z0], dtype=np.float64)
    norm = float(np.hypot(*v))
    return v / norm if norm > 0.0 else v


def _through_pairs(sampled) -> dict[tuple[int, int], tuple[int, int]]:
    """#591: at each point where pieces end, the ends that carry one road
    through it: the most important class there, the same road class, and
    the straightest pairs first, turning by at most 90 degrees. Returns
    ``(piece, end) -> (other piece, other end)`` both ways."""
    ends: dict[tuple[float, float], list[tuple[int, int]]] = {}
    for index, (piece, _, _, _) in enumerate(sampled):
        for end in (0, -1):
            ends.setdefault(_end_key(piece, end), []).append((index, end))
    # Every piece through a point, ending there or not, sets its top class.
    through_level: dict[tuple[float, float], int] = {}
    for piece, _, _, _ in sampled:
        for c in piece.feature["geometry"]["coordinates"]:
            key = (round(float(c[0]), 7), round(float(c[1]), 7))
            if key in ends:
                through_level[key] = max(through_level.get(key, piece.level), piece.level)

    def _kind(piece):
        props = piece.feature.get("properties") or {}
        return (piece.rail, props.get("rail_kind") if piece.rail else props.get("highway"))

    pairs: dict[tuple[int, int], tuple[int, int]] = {}
    for key, members in ends.items():
        top = through_level[key]
        here = [
            (index, end) for index, end in members
            if sampled[index][0].level == top
            and float(sampled[index][0].weight[end]) > 0.0
        ]
        if len(here) < 2:
            continue
        candidates = []
        for a in range(len(here)):
            for b in range(a + 1, len(here)):
                (ia, ea), (ib, eb) = here[a], here[b]
                pa, pb = sampled[ia][0], sampled[ib][0]
                if ia == ib or _kind(pa) != _kind(pb):
                    continue
                # Straight on: the two headings point away from each other.
                turn = float(np.dot(_end_heading(pa, ea), _end_heading(pb, eb)))
                if turn <= 0.0:
                    candidates.append((turn, here[a], here[b]))
        for _, one, two in sorted(candidates, key=lambda c: c[0]):
            if one in pairs or two in pairs:
                continue
            pairs[one] = two
            pairs[two] = one
    return pairs


def _smooth_profiles(sampled) -> list[np.ndarray]:
    """Set each piece's ``profile``: its ``natural`` height smoothed along
    it. Returns each piece's kernel support.

    #591: the network splits a road at every junction a side road joins it
    at. Smoothed on its own, each half ended on the raw ground of the
    junction (point reflection), so a dip in the ground there came back in
    the bed. Pieces that carry one road through a junction are chained and
    smoothed as one road; only a real end (a dead end, the map's edge, the
    water) is reflected.
    """
    pairs = _through_pairs(sampled)
    supports: list[np.ndarray | None] = [None] * len(sampled)
    done = [False] * len(sampled)
    for start in range(len(sampled)):
        if done[start]:
            continue
        # Walk back to one end of the chain (or round a ring to ``start``).
        index, end = start, 0
        while (index, end) in pairs:
            other, other_end = pairs[(index, end)]
            index, end = other, (-1 if other_end == 0 else 0)
            if index == start:
                break
        # ``(index, end)`` is the chain's free end; walk forward from it.
        chain: list[tuple[int, bool]] = []          # (piece, reversed)
        seen: set[int] = set()
        while index not in seen:
            seen.add(index)
            chain.append((index, end == -1))
            leave = 0 if end == -1 else -1
            if (index, leave) not in pairs:
                break
            index, end = pairs[(index, leave)]
        sigma = max(sampled[i][3] for i, _ in chain)
        heights, weights, sizes = [], [], []
        for k, (i, flipped) in enumerate(chain):
            piece = sampled[i][0]
            h = piece.natural[::-1] if flipped else piece.natural
            w = piece.weight[::-1] if flipped else piece.weight
            if k:                    # the junction's station is shared
                h, w = h[1:], w[1:]
            heights.append(h)
            weights.append(w)
            sizes.append(len(h))
        profile, support = _smooth_along(np.concatenate(heights), np.concatenate(weights), sigma)
        offset = 0
        for k, (i, flipped) in enumerate(chain):
            lo = offset - (1 if k else 0)
            hi = offset + sizes[k]
            p, sup = profile[lo:hi], support[lo:hi]
            if flipped:
                p, sup = p[::-1], sup[::-1]
            sampled[i][0].profile = p.copy()
            supports[i] = sup.copy()
            done[i] = True
            offset = hi
    return supports


def _pieces(
    road_features, transformer, elevation, keep, cell_size_m, counts=None, lay=None,
    on_ground=None, water=None,
) -> list[_Piece]:
    """The roads that get a bed, sampled every half cell along their centre
    lines, each with the natural ground under it. ``counts["structures"]``
    is raised for every bridge or tunnel left out.

    ``lay`` (``build_road_bed``): where it opens water ``keep`` holds off (a
    stream crossing, #336), the stations the ground beside the water cannot
    give a height are bridged, straight from the last good station on one
    side to the first on the other. #711: only a stretch of the piece that
    crosses the water there (a station on ``water``): the strip a narrow
    way's crossing opens (``stream_crossings``) runs on to the road it
    leaves, and that road, running along the stream, was bridged there from
    stations 20 m away, humped where each crossing way met it.

    ``on_ground`` (#668): tells of a way's properties whether a way tagged as
    a bridge is built on the ground all the same (``path_fords``); it then
    gets a bed like any other."""
    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return []
    width_m, depth_m = size
    rows, cols = elevation.shape
    step = cell_size_m / 2.0
    pieces: list[_Piece] = []
    # (piece, inside, opened, sigma in samples): every piece is sampled
    # first, so a through road split at a junction is smoothed as one (#591).
    sampled: list[tuple[_Piece, np.ndarray, np.ndarray | None, float]] = []
    for feature in (road_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        if geom.get("type") != "LineString":
            continue
        if _is_structure(props) and not (on_ground is not None and on_ground(props)):
            if counts is not None:
                counts["structures"] = counts.get("structures", 0) + 1
            continue
        # A railway (#355) is a piece like a road, with a wider, much
        # smoother profile; ``_lay_rail_tier`` gives it its own cross section.
        rail_width = _rail_width_m(feature)
        rail = rail_width is not None
        built = rail_width if rail else _built_width_m(feature)
        if rail:
            sigma_m = RAIL_BED_PROFILE_SIGMA_M
        elif props.get("highway") in AEROWAY_ROAD_CLASSES:
            # #390: a runway keeps a grade of about 1 %, not the ground's.
            sigma_m = AEROWAY_BED_PROFILE_SIGMA_M
        else:
            sigma_m = ROAD_BED_PROFILE_SIGMA_M
        reach = sigma_m * 4.0
        coords = geom.get("coordinates") or []
        if built is None or len(coords) < 2:
            continue
        arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
        vx, vz = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        if (
            vx.max() < -reach or vx.min() > width_m + reach
            or vz.max() < -reach or vz.min() > depth_m + reach
        ):
            continue
        vertex_s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(vx), np.diff(vz)))])
        length = float(vertex_s[-1])
        if length <= 0.0:
            continue
        piece = _Piece()
        piece.feature = feature
        piece.rail = rail
        piece.level = (
            (_RAIL_LEVEL + (props.get("rail_kind") == RAIL_KIND_LINE)) if rail
            else _level(feature)
        )
        piece.width = float(built)
        piece.street = props.get("highway") in ROAD_STREET_CLASSES
        piece.ditch = bool(props.get(ROAD_DITCH_PROP))
        piece.vertex_s = vertex_s
        piece.abutment = None
        piece.s = np.linspace(0.0, length, max(2, int(math.ceil(length / step)) + 1))
        piece.x = np.interp(piece.s, vertex_s, vx)
        piece.z = np.interp(piece.s, vertex_s, vz)
        piece.natural = sample_surface_local(elevation, piece.x, piece.z, size).astype(np.float64)
        inside = (
            (piece.x >= 0.0) & (piece.x <= width_m) & (piece.z >= 0.0) & (piece.z <= depth_m)
        )
        piece.weight = inside.astype(np.float64)
        if keep is not None:
            col = np.clip(np.rint(piece.x / width_m * (cols - 1)).astype(np.intp), 0, cols - 1)
            row = np.clip(
                np.rint((rows - 1) - piece.z / depth_m * (rows - 1)).astype(np.intp), 0, rows - 1,
            )
            piece.weight *= keep[row, col]
        piece.beside = None
        if water is not None and keep is not None and not rail and inside.any():
            # #711: the stations that run along the water, not across it:
            # its centre line is off the water here and further than the
            # water's feather from where it crosses. They take their height
            # from their own ground and get a bed on their own carriageway
            # (``build_road_bed``); only the ground beyond it keeps off.
            wet = inside & water[row, col]
            reach = ROAD_BED_WATER_FEATHER_M + 2.0 * cell_size_m
            # The line carried on past each end: a road that stops short of
            # the water (a bridge's approach, a way split where it crosses)
            # is heading across it, not along.
            wet_s = [piece.s[wet]]
            for end, toward in ((0, -1.0), (-1, 1.0)):
                other = 1 if end == 0 else -2
                dx, dz = piece.x[end] - piece.x[other], piece.z[end] - piece.z[other]
                norm = math.hypot(dx, dz)
                if norm <= 0.0:
                    continue
                ahead = np.arange(step, reach + step, step)
                ex = piece.x[end] + dx / norm * ahead
                ez = piece.z[end] + dz / norm * ahead
                ok = (ex >= 0.0) & (ex <= width_m) & (ez >= 0.0) & (ez <= depth_m)
                if not ok.any():
                    continue
                ec = np.rint(ex[ok] / width_m * (cols - 1)).astype(np.intp)
                er = np.rint((rows - 1) - ez[ok] / depth_m * (rows - 1)).astype(np.intp)
                hit = water[er, ec]
                if hit.any():
                    wet_s.append(piece.s[end] + toward * ahead[ok][hit])
            wet_s = np.sort(np.concatenate(wet_s))
            if wet_s.size:
                at = np.clip(np.searchsorted(wet_s, piece.s), 1, len(wet_s)) - 1
                gap = np.minimum(
                    np.abs(piece.s - wet_s[at]),
                    np.abs(piece.s - wet_s[np.minimum(at + 1, len(wet_s) - 1)]),
                )
                beside = inside & (gap > reach)
            else:
                beside = inside.copy()
            beside &= keep[row, col] < 1.0
            if beside.any():
                piece.beside = beside
                piece.weight = np.where(beside, 1.0, piece.weight)
        # #668: a path wholly beside the water (a short way over a stream)
        # is kept: its ford is laid through the water all the same.
        beside_water = on_ground is not None and not rail and _is_ford_way(props) and inside.any()
        if not piece.weight.any() and not beside_water:
            continue
        opened = None
        if lay is not None and lay is not keep:
            opened = inside & (lay[row, col] > keep[row, col])
            if water is not None and opened.any():
                opened = _crossing_runs(opened, inside & water[row, col])
        sampled.append((piece, inside, opened, max(sigma_m / step, 0.5)))
    supports = _smooth_profiles(sampled)
    if any(piece.rail for piece, _, _, _ in sampled):
        # #733: the bed either side of a bridge over water is one line's.
        rail_bed.carry_over_bridges(
            [piece for piece, _, _, _ in sampled], [sigma for _, _, _, sigma in sampled], _smooth_along,
        )
    for (piece, inside, opened, _), support in zip(sampled, supports):
        piece.valid = inside & (support >= _MIN_SUPPORT)
        if opened is not None and piece.valid.any():
            # Near the water the ground on one side outweighs the other, so
            # every station of the opened stretch is bridged, not only the
            # ones with no height at all.
            good = np.flatnonzero(piece.valid & ~opened)
            if opened.any() and good.size >= 2:
                at = np.flatnonzero(opened)
                # Only between two good stations, never past a road's end.
                at = at[(at > good[0]) & (at < good[-1])]
                piece.profile[at] = np.interp(at, good, piece.profile[good])
                piece.valid[at] = True
        if not piece.valid.any() and on_ground is not None and not piece.rail and _is_ford_way(
            piece.feature.get("properties") or {}
        ):
            # No ground of its own to take a height from: the ground as it
            # is. Laid only where a ford is shaped (``path_fords``).
            piece.valid = inside.copy()
        if piece.valid.any():
            pieces.append(piece)
    return pieces


def _crossing_runs(opened: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """``opened`` with only its runs of stations (contiguous) that hold a
    ``wet`` station: the stretches where a piece crosses the water."""
    keep = np.zeros_like(opened)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], opened.astype(np.int8), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        if wet[start:stop].any():
            keep[start:stop] = True
    return keep


def _ease_in(s: np.ndarray, ats: list[float], deltas: list[float], blend: float) -> np.ndarray:
    """A change of ``deltas[k]`` at ``ats[k]`` along a piece with stations
    ``s``, eased back to nothing over ``blend`` on either side (between two
    points closer than ``2 * blend``, straight from one to the other)."""
    length = float(s[-1])
    xs: list[float] = []
    ys: list[float] = []
    if ats[0] > blend:
        xs.append(ats[0] - blend)
        ys.append(0.0)
    for k, (at, delta) in enumerate(zip(ats, deltas)):
        xs.append(at)
        ys.append(delta)
        following = ats[k + 1] if k + 1 < len(ats) else None
        if following is None:
            if length - at > blend:
                xs.append(at + blend)
                ys.append(0.0)
        elif following - at > 2.0 * blend:
            xs.extend((at + blend, following - blend))
            ys.extend((0.0, 0.0))
    return np.interp(s, xs, ys)


def _pin_rails_at_crossings(pieces: list[_Piece], seated: Optional[list] = None) -> None:
    """Bring each railway piece to the road's own height at its level
    crossings (#355), eased in over ``RAIL_CROSSING_BLEND_M`` along the line.

    The junction join that follows then gives the road the track's height
    there; with the track already at the road's, the road is hardly moved.
    Without this a road crossing an embankment 3 m high would climb it
    within ``ROAD_BED_JUNCTION_BLEND_M``, at 20 %.

    ``seated`` (#805): the road bridges, for the second pass once they are
    seated. A bridge beside the crossing moves the road (Sunne: 0.5 m), and
    the rails follow it: to the height of the road laid last there, whose bed
    has the ground, not the mean of the roads. Not where one of the decks
    stands over the rails within the ease: it was lifted clear of them as
    they lay.
    """
    road_heights: dict[tuple[float, float], list[float]] = {}
    tiers: dict[tuple[float, float], tuple] = {}
    for piece in pieces:
        if piece.rail:
            continue
        coords = piece.feature["geometry"]["coordinates"]
        for vertex, coord in enumerate(coords):
            at = float(piece.vertex_s[vertex])
            if float(np.interp(at, piece.s, piece.valid.astype(np.float64))) < 0.5:
                continue
            key = (round(float(coord[0]), 7), round(float(coord[1]), 7))
            if seated is not None and _tier(piece) != tiers.setdefault(key, _tier(piece)):
                if _tier(piece) < tiers[key]:
                    continue
                tiers[key] = _tier(piece)
                road_heights[key] = []
            road_heights.setdefault(key, []).append(float(np.interp(at, piece.s, piece.profile)))
    if not road_heights:
        return
    for piece in pieces:
        if not piece.rail:
            continue
        coords = piece.feature["geometry"]["coordinates"]
        at_delta: dict[float, float] = {}
        for vertex, coord in enumerate(coords):
            key = (round(float(coord[0]), 7), round(float(coord[1]), 7))
            if key not in road_heights:
                continue
            at = float(piece.vertex_s[vertex])
            if float(np.interp(at, piece.s, piece.valid.astype(np.float64))) < 0.5:
                continue
            at_delta[at] = float(np.mean(road_heights[key])) - float(np.interp(at, piece.s, piece.profile))
        if seated:
            from services.road_bridges import under_a_deck

            for at, delta in at_delta.items():
                near = np.flatnonzero(np.abs(piece.s - at) <= RAIL_CROSSING_BLEND_M)[::2]
                if abs(delta) > 0.01 and any(
                        under_a_deck(seated, float(piece.x[k]), float(piece.z[k])) for k in near):
                    at_delta[at] = 0.0
        if at_delta:
            ats = sorted(at_delta)
            piece.profile = piece.profile + _ease_in(
                piece.s, ats, [at_delta[at] for at in ats], RAIL_CROSSING_BLEND_M,
            )


# #662: how far along a lesser road the junction is looked at for the stretch
# that lies on the more important road's level bed, and how far along that
# road its heights are read. A side road at a right angle leaves a 13 m road's
# bed after 8.5 m; one that leaves at 15 degrees after 33 m.
_HOLD_WINDOW_M = 40.0


def _tier(piece: _Piece) -> tuple[int, bool, float]:
    """The order the beds are laid in (``build_road_bed``): the later one
    has the ground where two overlap."""
    return (piece.level, piece.street, piece.width)


def _held_span(piece: _Piece, at: float, tops: list[_Piece]):
    """#662: the stretch of ``piece`` round its station ``at`` (a junction)
    whose centre line runs on the level bed of ``tops``, the roads laid over
    it there: the stations, and the bed's height abreast of each (the height
    ``build_road_bed`` gives the ground there). ``None`` when the piece
    leaves the bed within a station of the junction, or never leaves it."""
    flat = tops[0].width / 2.0 + ROAD_BED_MARGIN_M
    x0 = float(np.interp(at, piece.s, piece.x))
    z0 = float(np.interp(at, piece.s, piece.z))
    sx, sz, heights, joined = [], [], [], []
    for top in tops:
        near = top.valid & (np.hypot(top.x - x0, top.z - z0) <= _HOLD_WINDOW_M + flat + 2.0)
        if not near.any():
            continue
        sx.append(top.x[near])
        sz.append(top.z[near])
        heights.append(top.profile[near])
        joined.append(np.append(np.diff(np.flatnonzero(near)) == 1, False))
    if not sx:
        return None
    sx, sz = np.concatenate(sx), np.concatenate(sz)
    heights, joined = np.concatenate(heights), np.concatenate(joined)
    window = np.flatnonzero(piece.valid & (np.abs(piece.s - at) <= _HOLD_WINDOW_M))
    stations = np.unique(np.append(piece.s[window], at))
    points = np.column_stack([
        np.interp(stations, piece.s, piece.x), np.interp(stations, piece.s, piece.z),
    ])
    _, nearest = cKDTree(np.column_stack([sx, sz])).query(points)
    dist, bed = _project(points, nearest, sx, sz, heights, joined)
    on_bed = dist <= flat
    node = int(np.searchsorted(stations, at))
    if not on_bed[node]:
        return None
    lo = hi = node
    while lo > 0 and on_bed[lo - 1] and stations[lo] - stations[lo - 1] <= 2.0 * (piece.s[1] - piece.s[0]):
        lo -= 1
    while hi < len(stations) - 1 and on_bed[hi + 1] and stations[hi + 1] - stations[hi] <= 2.0 * (piece.s[1] - piece.s[0]):
        hi += 1
    if hi - lo < 2:
        return None
    if (lo == 0 and stations[0] <= piece.s[0] < at) or (
            hi == len(stations) - 1 and stations[-1] >= piece.s[-1] > at):
        # A stub that never leaves the bed has no stretch of its own to be
        # eased on: its far end keeps the height it had (a bridge's end is
        # seated on it, ``road_bridges.seat_bridges``, #447).
        return None
    return stations[lo:hi + 1], bed[lo:hi + 1], float(bed[node])


def _join_at_junctions(pieces: list[_Piece]) -> int:
    """Give the roads that meet at a point of the network one height there.

    The most important road through the junction keeps its own; roads of one
    class meet in the middle. Every other road is moved onto that height and
    eased back to its own over ``ROAD_BED_JUNCTION_BLEND_M``. Returns the
    number of junctions: points of the network that two or more roads share.

    #662: a road that meets one laid over it (a more important class, or a
    street or a wider road of its own class) takes that road's bed height
    for as long as its centre line runs on that road's level bed (built / 2 +
    ``ROAD_BED_MARGIN_M``), abreast of each station, and is eased back to its
    own from the bed's edge, not from the junction's point. The ground there
    is the other road's (it is laid last), level across it: a side road that
    left the point on its own grade lay under that ground where it fell away
    (0.19 m at 5 m on a 4 % road) and hung over it where it climbed. The more
    important road keeps its heights; airside strips (their own hold below)
    and railways (a crossing is pinned first) are left as they were.
    """
    nodes: dict[tuple[float, float], list[tuple[int, float]]] = {}
    for index, piece in enumerate(pieces):
        coords = piece.feature["geometry"]["coordinates"]
        for vertex, coord in enumerate(coords):
            key = (round(float(coord[0]), 7), round(float(coord[1]), 7))
            nodes.setdefault(key, []).append((index, float(piece.vertex_s[vertex])))
    shared = [
        members for members in nodes.values()
        if len({index for index, _ in members}) > 1
    ]
    if not shared:
        return 0
    # #390: the ends of each piece that no other piece shares. An airside
    # strip is eased back to its own ground by such an end: a taxiway
    # shorter than the 100 m ease otherwise ended off its ground, in a step.
    joined_at = {key for key, members in nodes.items() if len({i for i, _ in members}) > 1}

    def _free(piece, end):
        c = piece.feature["geometry"]["coordinates"][end]
        return (round(float(c[0]), 7), round(float(c[1]), 7)) not in joined_at

    blend = ROAD_BED_JUNCTION_BLEND_M
    # Twice: the height a road gives a junction can itself have been moved by
    # the junction next to it.
    airside = [
        (p.feature.get("properties") or {}).get("highway") in AEROWAY_ROAD_CLASSES
        for p in pieces
    ]
    # #390: (level, station, height, hold) per airside piece, from the last
    # pass; level is the most important strip's at that junction.
    held: dict[int, list[tuple[int, float, float, float]]] = {}
    for _ in range(2):
        anchors: dict[int, dict[float, list[float]]] = {}
        held = {}
        # #662: (stations, change of height at each) per piece and junction.
        spans: dict[int, dict[float, tuple[np.ndarray, np.ndarray]]] = {}
        for members in shared:
            here = []
            for index, at in members:
                piece = pieces[index]
                if float(np.interp(at, piece.s, piece.valid.astype(np.float64))) < 0.5:
                    continue        # under water or off the map there
                here.append((index, at, float(np.interp(at, piece.s, piece.profile))))
            if len({index for index, _, _ in here}) < 2:
                continue
            top = max(pieces[index].level for index, _, _ in here)
            height = float(np.mean([h for index, _, h in here if pieces[index].level == top]))
            for index, at, own in here:
                anchors.setdefault(index, {}).setdefault(at, []).append(height - own)
            # #662: the stretch of each road that lies on the level bed of
            # the roads laid over it here.
            roads_here = [
                index for index, _, _ in here
                if not pieces[index].rail and not airside[index]
            ]
            for index, at, own in here:
                piece = pieces[index]
                over = [
                    o for o in roads_here
                    if o != index and _tier(pieces[o]) > _tier(piece)
                ]
                if index not in roads_here or not over:
                    continue
                best = max(_tier(pieces[o]) for o in over)
                span = _held_span(
                    piece, at, [pieces[o] for o in dict.fromkeys(over) if _tier(pieces[o]) == best],
                )
                if span is None:
                    continue
                stations, bed, bed_at = span
                # The junction's own height stands; the bed's heights are
                # taken relative to it.
                change = bed + (height - bed_at) - np.interp(stations, piece.s, piece.profile)
                spans.setdefault(index, {})[at] = (stations, change)
            # An airside strip is held at the junction's height as far as
            # the widest other airside strip there reaches, then eased: the
            # strips are 20-60 m wide, and a taxiway leaving a runway on its
            # own grade met the runway's flat bed at the bed's edge in a
            # step (a 27 % ramp on the Hamar test map).
            for index, at, _ in here:
                if not airside[index]:
                    continue
                reach = max(
                    (pieces[o].width / 2.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M
                     for o, _, _ in here if o != index and airside[o]),
                    default=0.0,
                )
                if reach > 0.0:
                    held.setdefault(index, []).append((top, at, height, reach))
        for index, at_delta in anchors.items():
            piece = pieces[index]
            # A railway is eased over a railway's distance (#355): over a
            # road's 15 m a step of a metre between two tracks at a switch
            # would be a 7 % grade.
            if piece.rail:
                blend = RAIL_CROSSING_BLEND_M
            elif (piece.feature.get("properties") or {}).get("highway") in AEROWAY_ROAD_CLASSES:
                # #390: two runway strips 20-60 m wide meet over a runway's
                # distance, or the step between them is a ramp.
                blend = AEROWAY_JUNCTION_BLEND_M
            else:
                blend = ROAD_BED_JUNCTION_BLEND_M
            length = float(piece.s[-1])
            # One group of (station, change) per junction: the point itself,
            # or the stretch on the other road's bed (#662). A group stops
            # where the one before it ended.
            groups: list[tuple[list[float], list[float]]] = []
            reached = -math.inf
            for at in sorted(at_delta):
                span = spans.get(index, {}).get(at)
                if span is None:
                    group = ([at], [float(np.mean(at_delta[at]))])
                else:
                    keep = span[0] > reached
                    group = (span[0][keep].tolist(), span[1][keep].tolist())
                if not group[0] or group[0][0] <= reached:
                    continue
                groups.append(group)
                reached = group[0][-1]
            xs: list[float] = []
            ys: list[float] = []
            if groups[0][0][0] > blend:
                xs.append(groups[0][0][0] - blend)
                ys.append(0.0)
            for k, (stations, changes) in enumerate(groups):
                xs.extend(stations)
                ys.extend(changes)
                end = stations[-1]
                following = groups[k + 1][0][0] if k + 1 < len(groups) else None
                if following is None:
                    if length - end > blend:
                        xs.append(end + blend)
                        ys.append(0.0)
                elif following - end > 2.0 * blend:
                    xs.extend((end + blend, following - blend))
                    ys.extend((0.0, 0.0))
            if airside[index]:
                if xs[0] > 0.0 and ys[0] != 0.0 and _free(piece, 0):
                    xs.insert(0, 0.0)
                    ys.insert(0, 0.0)
                if xs[-1] < length and ys[-1] != 0.0 and _free(piece, -1):
                    xs.append(length)
                    ys.append(0.0)
            piece.profile = piece.profile + np.interp(piece.s, xs, ys)
    for index, holds in held.items():
        piece = pieces[index]
        # The junction with the more important strip is applied last: where
        # a taxiway meets another taxiway beside the runway, the runway's
        # height is the one that stands.
        length = float(piece.s[-1])
        for top, at, height, reach in sorted(holds, key=lambda h: h[0]):
            away = np.abs(piece.s - at)
            weight = np.empty_like(away)
            for side, toward in ((piece.s < at, -1), (piece.s >= at, 1)):
                # The ease ends where the next junction's held stretch
                # begins, or at a free end, never past it: a 76 m taxiway
                # between two junctions was otherwise pulled off one
                # junction's height by the other's 100 m ease.
                room = np.inf
                # A runway's hold stands over a less important junction
                # inside its own held stretch (a taxiway junction beside the
                # runway); its ease stops at any junction beyond.
                for other_top, other, _, other_reach in holds:
                    gap = (other - at) * toward
                    if gap <= 0.0 or (other_top < top and gap <= reach):
                        continue
                    room = min(room, gap - other_reach)
                if _free(piece, 0 if toward < 0 else -1):
                    room = min(room, at if toward < 0 else length - at)
                hold, ease = reach, AEROWAY_JUNCTION_BLEND_M
                if room < reach + ease:
                    hold = reach if room > 2.0 * reach else max(room, 0.0) / 2.0
                    ease = max(room - hold, 1e-6)
                weight[side] = np.clip((away[side] - hold) / ease, 0.0, 1.0)
            piece.profile = height * (1.0 - weight) + piece.profile * weight
    return len(shared)


def _project(points, station, sx, sz, heights, joined):
    """Distance from each of ``points`` to the centre line, and the centre
    line's height abreast of it.

    ``station`` is the nearest station to each point. The centre line runs
    through it to the station before and the one after (where ``joined`` says
    they belong to the same road); the point is dropped onto whichever of the
    two stretches is nearer, and the height read there. Taking the station's
    own height instead steps by half a station's climb, 10 cm on a 20 % grade.
    """
    px, pz = points[:, 0], points[:, 1]
    best_d = np.hypot(px - sx[station], pz - sz[station])
    best_h = heights[station].copy()
    last = len(sx) - 1
    for a, b in ((station, np.minimum(station + 1, last)), (np.maximum(station - 1, 0), station)):
        usable = joined[a] & (a != b)
        ax, az = sx[a], sz[a]
        dx, dz = sx[b] - ax, sz[b] - az
        span = dx * dx + dz * dz
        t = np.zeros(len(px))
        np.divide((px - ax) * dx + (pz - az) * dz, span, out=t, where=usable & (span > 0))
        np.clip(t, 0.0, 1.0, out=t)
        d = np.hypot(px - (ax + t * dx), pz - (az + t * dz))
        better = usable & (d < best_d)
        best_d = np.where(better, d, best_d)
        best_h = np.where(better, heights[a] + t * (heights[b] - heights[a]), best_h)
    return best_d, best_h


# #729/#738: a cell's distance to the carriageway that has it, kept in bytes.
_CLAIM_STEP_M = 0.05
_NO_CLAIM = 255
# How many of the nearest stations are looked through for another road's.
_NEIGHBOUR_STATIONS = 24


def _pull(outside: np.ndarray) -> np.ndarray:
    """How strongly a road holds a cell ``outside`` metres off its
    carriageway: without limit on it, nothing from its margin's edge on."""
    return np.maximum(1.0 / np.maximum(outside, 1e-6) - 1.0 / ROAD_BED_MARGIN_M, 0.0)


def _share(outside: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """The part a road laid now takes of each cell, ``outside`` metres off
    its own carriageway, where another road's bed already lies, ``theirs``
    metres off that one's (#729, #738).

    Two roads that run side by side at different heights both have a margin
    on the ground between them. The one laid last took all of it, and its
    shoulder too, up to and over the other's carriageway: a bank stood on
    that road's edge. Each now has its own carriageway, the later one first
    where the two overlap, and the ground between is shared by how near it
    lies to each. Where they meet they have one height, and nothing differs."""
    mine, other = _pull(outside), _pull(theirs)
    share = np.ones(len(outside), dtype=np.float32)
    held = (other > 0.0) & (outside > 0.0)
    share[held] = mine[held] / (mine[held] + other[held])
    return share


# The through road has the ground this far off its carriageway whole, from a
# branch of its own tier:
# the vertex its edge is read from lies within a cell of it.
_FIRST_CLAIM_M = 1.0
# A more important road has its level bed: a lesser one beside it keeps its own
# ground from the shoulder on. Less than ``ROAD_BED_MARGIN_M`` by a hair, or a
# cell just at the margin's edge goes to one or the other by rounding. With
# 1 m the lesser road's bed lay on the street's edge (Lillehammer, 0.3-1.0 m).
_GREATER_CLAIM_M = ROAD_BED_MARGIN_M - 0.25
_PAIR = 1 << 32


def _loose_ends(pieces) -> list[Optional[np.ndarray]]:
    """For each road that ends beside a more important one, not joined to
    it, how much less each of its stations claims of that one's margin and
    shoulder, 0-1: all of it as far from the end as those reach, nothing
    ``ROAD_BED_JUNCTION_BLEND_M`` further on. ``None`` for a road with no such end.

    A path mapped up to a street but not joined to it (alone, or where a few
    paths meet) comes up on the street's own shoulder. With the ground there
    shared, it ended in a step of up to 2 m beside the street (Lillehammer).
    So does a path that joins one there."""
    roads = [(i, p) for i, p in enumerate(pieces) if not p.rail and len(p.s)]
    if not roads:
        return [None] * len(pieces)
    on: dict[tuple[float, float], set[int]] = {}
    for index, piece in roads:
        for c in piece.feature["geometry"]["coordinates"]:
            on.setdefault((round(float(c[0]), 7), round(float(c[1]), 7)), set()).add(index)
    tree = cKDTree(np.vstack([np.column_stack([p.x, p.z]) for _, p in roads]))
    owner = np.concatenate([np.full(len(p.s), i, dtype=np.int32) for i, p in roads])
    beside = ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M
    reach = max(p.width for _, p in roads) / 2.0 + beside
    out: list[Optional[np.ndarray]] = [None] * len(pieces)
    for index, piece in roads:
        for end, at in ((0, 0.0), (-1, float(piece.s[-1]))):
            here = (float(piece.x[end]), float(piece.z[end]))
            joined = on[_end_key(piece, end)]
            if any(_tier(pieces[i]) > _tier(piece) for i in joined):
                continue
            close = tree.query_ball_point(here, reach)
            if not any(
                _tier(pieces[owner[k]]) > _tier(piece)
                and math.dist(here, tree.data[k]) <= pieces[owner[k]].width / 2.0 + beside
                for k in close
            ):
                continue
            past = np.abs(piece.s - at) - beside
            near = np.clip(1.0 - past / ROAD_BED_JUNCTION_BLEND_M, 0.0, 1.0)
            out[index] = near if out[index] is None else np.maximum(out[index], near)
    # A path that joins a loose stretch comes up with it.
    first = [None if o is None else o.copy() for o in out]
    for index, piece in roads:
        for end, at in ((0, 0.0), (-1, float(piece.s[-1]))):
            here = (float(piece.x[end]), float(piece.z[end]))
            held = 0.0
            for other in on[_end_key(piece, end)]:
                if other != index and first[other] is not None and pieces[other].level == piece.level:
                    met = int(np.hypot(pieces[other].x - here[0], pieces[other].z - here[1]).argmin())
                    held = max(held, float(first[other][met]))
            if held > 0.0:
                near = held * np.clip(1.0 - np.abs(piece.s - at) / ROAD_BED_JUNCTION_BLEND_M, 0.0, 1.0)
                out[index] = near if out[index] is None else np.maximum(out[index], near)
    return out


def _branches(pieces) -> Optional[np.ndarray]:
    """``branch * _PAIR + through`` for each road (index in ``pieces``)
    that ends on another of its tier that goes on through that point."""
    ends: dict[tuple[float, float], list[tuple[int, int]]] = {}
    for index, piece in enumerate(pieces):
        for end in (0, -1):
            ends.setdefault(_end_key(piece, end), []).append((index, end))
    through: dict[tuple[float, float], set[int]] = {}
    for index, piece in enumerate(pieces):
        for c in piece.feature["geometry"]["coordinates"][1:-1]:
            key = (round(float(c[0]), 7), round(float(c[1]), 7))
            if key in ends:
                through.setdefault(key, set()).add(index)
    for (index, end) in _through_pairs([(piece, None, None, None) for piece in pieces]):
        through.setdefault(_end_key(pieces[index], end), set()).add(index)
    out = {
        index * _PAIR + other
        for key, members in ends.items() for index, _ in members
        for other in through.get(key, ())
        if other != index and index not in through[key] and _tier(pieces[index]) == _tier(pieces[other])
    }
    return np.array(sorted(out), dtype=np.int64) if out else None


def _crowded(tree, sx, sz, piece_at, reach_m: float) -> Optional[np.ndarray]:
    """The stations with another road's of the same tier within ``reach_m``;
    ``None`` with none. Asked of every fourth station, for speed."""
    pick = np.arange(0, len(sx), 4)
    _, at = tree.query(
        np.column_stack([sx[pick], sz[pick]]), k=min(4 * _NEIGHBOUR_STATIONS, len(sx)),
        distance_upper_bound=reach_m + 4.0, workers=-1,
    )
    at = np.atleast_2d(at.T).T
    known = np.append(piece_at, -1)[at]
    near = ((known != piece_at[pick][:, None]) & (known >= 0)).any(axis=1)
    return np.repeat(near, 4)[:len(sx)] if near.any() else None


def _share_with_neighbour(
    bed, outside, points, station, crowded, tree, piece_at, sx, sz, heights, joined, built,
    branches,
):
    """``bed`` with the cells between two roads of one tier shared as
    ``_share`` does: the nearer one had them whole. A road that ends on
    another of its tier (``branches``, as ``_branches`` gives them) yields to
    it there as a lesser road does: a cycleway climbing off another one at a
    narrow angle put its bed on that one's edge."""
    ask = np.flatnonzero((outside < ROAD_BED_MARGIN_M) & crowded[station])
    if not ask.size:
        return bed
    _, at = tree.query(
        points[ask], k=min(_NEIGHBOUR_STATIONS, len(sx)),
        distance_upper_bound=built / 2.0 + ROAD_BED_MARGIN_M, workers=-1,
    )
    at = np.atleast_2d(at.T).T
    known = np.append(piece_at, -1)[at]
    other = (known >= 0) & (known != piece_at[station[ask]][:, None])
    has = other.any(axis=1)
    if not has.any():
        return bed
    ask, second = ask[has], at[has, other[has].argmax(axis=1)]
    dist, theirs = _project(points[ask], second, sx, sz, heights, joined)
    mine, other = outside[ask], np.maximum(dist - built / 2.0, 0.0)
    share = _share(mine, other)
    if branches is not None:
        me, you = piece_at[station[ask]].astype(np.int64), piece_at[second].astype(np.int64)
        yields = np.isin(me * _PAIR + you, branches)
        share[yields] = 1.0 - _share(np.maximum(other[yields] - _FIRST_CLAIM_M, 0.0), mine[yields])
        over = np.isin(you * _PAIR + me, branches)
        share[over] = _share(np.maximum(mine[over] - _FIRST_CLAIM_M, 0.0), other[over])
    bed = bed.copy()
    bed[ask] = theirs + (bed[ask] - theirs) * share
    return bed


def _ditch_allowance(
    no_ditch_mask: Optional[np.ndarray], shape: tuple[int, int], cell_size_m: float,
) -> Optional[np.ndarray]:
    """How deep a ditch may be cut at each cell, 0-1: none on ``no_ditch_mask``,
    full from ``ROAD_DITCH_FADE_M`` away from it, linear in between (in steps
    of one cell). ``None`` where nothing is excluded."""
    if no_ditch_mask is None or no_ditch_mask.shape != shape or not no_ditch_mask.any():
        return None
    steps = max(1, math.ceil(ROAD_DITCH_FADE_M / cell_size_m))

    def fade(mask):
        grown = mask.astype(bool)
        allowed = np.where(grown, np.float32(0.0), np.float32(1.0))
        if not grown.any():
            return allowed
        for step in range(1, steps):
            wider = ndimage.binary_dilation(grown)
            allowed[wider & ~grown] = step / float(steps)
            grown = wider
        return allowed

    # A cell's share depends on the mask within ``steps`` cells of it: tile
    # by tile, side by side (services.utils.tiles).
    return map_tiles(fade, steps, no_ditch_mask, dtype=np.float32)


def _path_strips(pieces) -> list:
    """The stretches of a ditch road with a foot or cycle path running along
    it (#637, ``services.path_strips``), in terrain metres."""
    from services.path_strips import StripLine, find_path_strips

    lines = []
    for piece in pieces:
        if piece.rail or len(piece.s) < 2:
            continue
        props = piece.feature.get("properties") or {}
        path = props.get(ROAD_KIND_PROP) == ROAD_KIND_FOOT_CYCLE
        if not path and not piece.ditch:
            continue
        lines.append(StripLine(piece.x, piece.z, piece.width, path=path, ditch=piece.ditch))
    return find_path_strips(lines)


def _strip_allowance(allowed, strips, shape, size, cell_size_m):
    """``allowed`` (``_ditch_allowance``) with no ditch on the path's side of
    a road along each of ``strips`` (#637): none inside a strip's
    ``ditch_free``, shallower towards it inside its ``fade``, and nothing
    changed anywhere else, so the road's other side keeps its ditch."""
    from services.path_strips import rasterize_polygons

    rows, cols = shape
    width_m, depth_m = size

    def to_pixel(x, z):
        return x / width_m * (cols - 1), (rows - 1) - z / depth_m * (rows - 1)

    free = rasterize_polygons([s.ditch_free for s in strips], shape, to_pixel)
    if not free.any():
        return allowed
    fade = rasterize_polygons([s.fade for s in strips], shape, to_pixel) | free
    faded = _ditch_allowance(free, shape, cell_size_m)
    out = np.ones(shape, dtype=np.float32) if allowed is None else allowed.copy()
    out[fade] = np.minimum(out[fade], faded[fade])
    return out


def _entrance_centres(piece) -> tuple[list[float], list[float]]:
    """Where field and forest entrances cross the ditch of ``piece``: metres
    along it, on its left and on its right.

    Drawn at random, seeded by the road's own coordinates and side, so a map
    regenerated from the same data gets the same entrances.
    """
    if ROAD_DITCH_CROSSING_EVERY_M is None:
        # #627 (owner, 2026-12-18): no entrance where nothing leads off the
        # road. The pipes go where a mapped way crosses the ditch
        # (``_way_crossings``).
        return [], []
    coords = piece.feature["geometry"]["coordinates"]
    length = float(piece.s[-1])
    low, high = ROAD_DITCH_CROSSING_EVERY_M
    sides = []
    for side in ("left", "right"):
        key = f"{coords[0][0]:.7f},{coords[0][1]:.7f},{coords[-1][0]:.7f},{coords[-1][1]:.7f},{side}"
        rng = np.random.default_rng(zlib.crc32(key.encode("ascii")))
        centres = []
        at = float(rng.uniform(0.0, high))
        while at < length:
            centres.append(at)
            at += float(rng.uniform(low, high))
        sides.append(centres)
    return sides[0], sides[1]


def _crossings(piece) -> tuple[np.ndarray, np.ndarray]:
    """How deep the ditch may be at each station of ``piece``, 0-1, on its
    left and on its right: 0 where a field or forest entrance crosses it."""
    half, ramp = ROAD_DITCH_CROSSING_WIDTH_M / 2.0, ROAD_DITCH_CROSSING_RAMP_M
    sides = []
    for centres in _entrance_centres(piece):
        allowed = np.ones(len(piece.s))
        for centre in centres:
            away = np.abs(piece.s - centre)
            np.minimum(allowed, np.clip((away - half) / ramp, 0.0, 1.0), out=allowed)
        sides.append(allowed)
    return sides[0], sides[1]


def _entrances(piece) -> list[dict]:
    """Every field and forest entrance of ``piece`` (#334): the point of the
    centre line it leaves from, the way along the road there (a unit vector,
    east and north) and the side (+1 left, -1 right), with the distance from
    the centre line to the middle of the ditch bottom.

    Where a culvert can go is for the caller to decide, on the finished
    ground: whether the ditch is really there beyond the entrance depends on
    everything else the terrain went through.
    """
    out = []
    s = piece.s
    if len(s) < 2 or float(s[-1]) <= 0.0:
        return out
    bottom = _ditch_bottom_m(piece)
    for sign, centres in zip((1, -1), _entrance_centres(piece)):
        for centre in centres:
            x = float(np.interp(centre, s, piece.x))
            z = float(np.interp(centre, s, piece.z))
            ahead = min(centre + 1.0, float(s[-1]))
            behind = max(centre - 1.0, 0.0)
            dx = float(np.interp(ahead, s, piece.x) - np.interp(behind, s, piece.x))
            dz = float(np.interp(ahead, s, piece.z) - np.interp(behind, s, piece.z))
            length = math.hypot(dx, dz)
            if length == 0.0:
                continue
            out.append({
                "x": x, "z": z, "along": (dx / length, dz / length), "side": sign,
                "bottom_m": bottom, "at_m": float(centre), "kind": "entrance",
            })
    return out


# A way crosses a road's ditch where it meets the ditch's line at this angle
# or more; below it the way runs along the road (a cycleway in the ditch line).
_WAY_CROSSING_MIN_ANGLE_DEG = 45.0
# The ditch's line is carried this far past a road's ends, so a way that
# joins at the node where the road was split is not missed between the two
# pieces; two records of one crossing closer than _WAY_SAME_M are one.
_WAY_LINE_PAST_END_M = 1.5
_WAY_SAME_M = 4.0


def _ditch_bottom_m(piece) -> float:
    """From the centre line of ``piece`` to the middle of its ditch bottom."""
    return piece.width / 2.0 + ROAD_BED_MARGIN_M + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M / 2.0


def _way_crossings(pieces) -> list[dict]:
    """Where a mapped way crosses the ditch of a road (#627): a driveway, a
    track or a side road leaving it, or a road crossing it. Its bed fills the
    ditch there, and in reality a pipe runs under that fill.

    One record per crossing and side, in the shape of ``_entrances``: the
    point of the ditch road's centre line abreast of the crossing, the way
    along that road, the side, and the distance to the ditch bottom; with
    ``kind`` ``"way"``, and ``mouth_m``: how far from the crossing, along the
    ditch, a pipe's mouth lies (the toe of the way's bed and shoulder, further
    where the way crosses at a slant). No pipe where one would lie in the bed
    of any way (``in_bed``): a junction of several ways, a way running beside.
    """
    from shapely.geometry import LineString
    from shapely.strtree import STRtree

    from config.roads import ROAD_CULVERT_LENGTH_M

    ditch_roads = [p for p in pieces if p.ditch and not p.rail and len(p.s) >= 2]
    ways = [p for p in pieces if not p.rail and len(p.s) >= 2]
    if not ditch_roads or not ways:
        return []
    lines = [LineString(np.column_stack([p.x, p.z])) for p in ways]
    tree = STRtree(lines)
    min_sin = math.sin(math.radians(_WAY_CROSSING_MIN_ANGLE_DEG))
    found: list[dict] = []
    for road in ditch_roads:
        bottom = _ditch_bottom_m(road)
        tx, tz = np.gradient(road.x), np.gradient(road.z)
        norm = np.hypot(tx, tz)
        norm[norm == 0.0] = 1.0
        tx, tz = tx / norm, tz / norm
        for side in (1, -1):
            # Left of the road is where the way along it turns anticlockwise.
            ox = road.x - tz * side * bottom
            oz = road.z + tx * side * bottom
            past = _WAY_LINE_PAST_END_M
            ox = np.concatenate([[ox[0] - tx[0] * past], ox, [ox[-1] + tx[-1] * past]])
            oz = np.concatenate([[oz[0] - tz[0] * past], oz, [oz[-1] + tz[-1] * past]])
            ditch_line = LineString(np.column_stack([ox, oz]))
            for k in tree.query(ditch_line):
                way = ways[int(k)]
                if way is road:
                    continue
                hit = ditch_line.intersection(lines[int(k)])
                if hit.is_empty:
                    continue
                points = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
                for point in points:
                    at = int(np.argmin(np.hypot(road.x - point.x, road.z - point.y)))
                    ax, az = float(tx[at]), float(tz[at])
                    wat = int(np.argmin(np.hypot(way.x - point.x, way.z - point.y)))
                    lo, hi = max(wat - 1, 0), min(wat + 1, len(way.s) - 1)
                    wx, wz = float(way.x[hi] - way.x[lo]), float(way.z[hi] - way.z[lo])
                    length = math.hypot(wx, wz)
                    if length == 0.0:
                        continue
                    sin = abs(ax * wz - az * wx) / length
                    if sin < min_sin:
                        continue
                    nx, nz = -az * side, ax * side
                    half = way.width / 2.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M
                    found.append({
                        "x": float(point.x - nx * bottom), "z": float(point.y - nz * bottom),
                        "along": (ax, az), "side": side, "bottom_m": bottom,
                        "kind": "way", "mouth_m": half / sin,
                        "highway": (way.feature.get("properties") or {}).get("highway"),
                    })
    # One crossing found from both pieces of a road split at the junction.
    out: list[dict] = []
    for record in found:
        px = record["x"] - record["along"][1] * record["side"] * record["bottom_m"]
        pz = record["z"] + record["along"][0] * record["side"] * record["bottom_m"]
        if any(math.hypot(px - qx, pz - qz) < _WAY_SAME_M for qx, qz in (o["_at"] for o in out)):
            continue
        out.append({**record, "_at": (px, pz)})
    # A pipe in the bed of any way is no pipe under a fill: the level bed of
    # every piece, as stations with the half width they keep clear.
    sx = np.concatenate([p.x for p in ways])
    sz = np.concatenate([p.z for p in ways])
    clear = np.concatenate([np.full(len(p.s), p.width / 2.0 + ROAD_BED_MARGIN_M) for p in ways])
    stations = cKDTree(np.column_stack([sx, sz]))
    reach = float(clear.max()) + 1.0
    for record in out:
        px, pz = record.pop("_at")
        ax, az = record["along"]
        samples = []
        for k in (1.0, -1.0):
            for back in (0.0, ROAD_CULVERT_LENGTH_M / 2.0, ROAD_CULVERT_LENGTH_M - 0.5):
                d = k * (record["mouth_m"] - back)
                samples.append((px + ax * d, pz + az * d))
        near = stations.query_ball_point(samples, reach)
        record["in_bed"] = any(
            math.hypot(sx[i] - x, sz[i] - z) < clear[i] - 0.25
            for (x, z), hits in zip(samples, near) for i in hits
        )
    return out


# Directions round a station for the relief rings, and the stride along the
# road at which the relief is sampled (it changes slowly; interpolated between).
_RELIEF_DIRECTIONS = 12
_RELIEF_STRIDE_M = 5.0


def _ditch_depth(piece, ground: np.ndarray, size) -> np.ndarray:
    """How deep the ditch beside ``piece`` is at each of its stations (#337):
    ``ROAD_DITCH_DEPTH_M`` moved by the lie of the land and a little seeded
    irregularity, kept within ``ROAD_DITCH_DEPTH_RANGE_M`` and smoothed along
    the road.

    * a hollow (the road's natural ground below the mean of the land on the
      relief rings round it) makes it deeper, a crest shallower;
    * a steep grade along the road makes it shallower;
    * two slow waves, seeded by the road like its entrances, make it uneven.

    ``ground`` is the terrain before any ditch is cut, in the layout
    ``sample_surface_local`` reads.
    """
    width_m, depth_m = size
    s = piece.s
    n = len(s)
    step = float(s[1] - s[0]) if n > 1 else 1.0

    # The relief, every few metres along the road.
    stride = max(1, int(round(_RELIEF_STRIDE_M / step)))
    at = np.unique(np.append(np.arange(0, n, stride), n - 1))
    angles = np.linspace(0.0, 2.0 * math.pi, _RELIEF_DIRECTIONS, endpoint=False)
    rx = np.concatenate([np.cos(angles) * r for r in ROAD_DITCH_RELIEF_RINGS_M])
    rz = np.concatenate([np.sin(angles) * r for r in ROAD_DITCH_RELIEF_RINGS_M])
    px = piece.x[at][:, None] + rx[None, :]
    pz = piece.z[at][:, None] + rz[None, :]
    ring = sample_surface_local(ground, px.ravel(), pz.ravel(), size).reshape(px.shape)
    inside = (px >= 0.0) & (px <= width_m) & (pz >= 0.0) & (pz <= depth_m) & np.isfinite(ring)
    count = inside.sum(axis=1)
    around = np.where(count > 0, np.where(inside, ring, 0.0).sum(axis=1) / np.maximum(count, 1), piece.natural[at])
    relief = np.interp(s, s[at], piece.natural[at] - around)
    deeper = np.clip(-relief * ROAD_DITCH_RELIEF_GAIN, -ROAD_DITCH_RELIEF_CAP_M, ROAD_DITCH_RELIEF_CAP_M)

    # The grade along the road, from its smoothed height.
    grade = np.abs(np.gradient(piece.profile, s)) if n > 1 else np.zeros(n)
    span = ROAD_DITCH_GRADE_SHALLOW - ROAD_DITCH_GRADE_FULL
    shallower = ROAD_DITCH_GRADE_CUT_M * np.clip((grade - ROAD_DITCH_GRADE_FULL) / span, 0.0, 1.0)

    # Two slow waves, seeded by the road's own ends.
    coords = piece.feature["geometry"]["coordinates"]
    key = f"{coords[0][0]:.7f},{coords[0][1]:.7f},{coords[-1][0]:.7f},{coords[-1][1]:.7f},depth"
    rng = np.random.default_rng(zlib.crc32(key.encode("ascii")))
    low, high = ROAD_DITCH_WOBBLE_WAVE_M
    wobble = np.zeros(n)
    for share in (0.6, 0.4):
        wave = float(rng.uniform(low, high))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        wobble += share * ROAD_DITCH_WOBBLE_M * np.sin(2.0 * math.pi * s / wave + phase)

    lo, hi = ROAD_DITCH_DEPTH_RANGE_M
    depth = np.clip(ROAD_DITCH_DEPTH_M + deeper - shallower + wobble, lo, hi)
    if n > 1:
        depth = ndimage.gaussian_filter1d(depth, ROAD_DITCH_DEPTH_SMOOTH_M / step / 2.0, mode="nearest")
    return depth


def _cut_ditches(work, pieces, lines_of, keep, apron, allowed, size, cell_size_m, touched):
    """Cut a ditch beside every road of ``pieces`` that may have one (#332),
    into ``work``, before any bed is laid.

    Beside the level bed the ground goes down to the bottom, along it, and up
    again to the natural ground::

        bed | inner slope | bottom | outer slope | natural

    The bottom lies ``_ditch_depth`` below the lower of the road and the
    natural ground there (about ``ROAD_DITCH_DEPTH_M``, deeper in a hollow,
    shallower on a crest or a steep grade), so on the downhill side the road sits on a bank
    with the ditch at its foot, and on the uphill side the ditch is cut into
    the slope. The inner slope starts at the road's height: it takes the place
    of the bed's shoulder, which is not laid again over the road's own ditch.

    Where the ditch may not be as deep (water, a building's apron, urban land,
    a slope too steep for one) the cell gets the bed's shoulder instead, in
    proportion. Each cell belongs to the ditch road whose centre line is
    nearest. Beds laid afterwards fill the ditch where another road crosses
    it, which is what makes a driveway or a junction.

    Returns ``(owner, cut, crossing, roads)``: for each cell the index into
    ``pieces`` of the road whose ditch it belongs to (-1 for none), the cells
    cut at least ``ROAD_DITCH_MIN_CUT_M`` below the shoulder, the cells of the
    field and forest entrances across it, and the number of roads that may
    have a ditch. The rasters are ``None`` when no road may.
    """
    shape = work.shape
    rows, cols = shape
    width_m, depth_m = size
    members = [(index, piece) for index, piece in enumerate(pieces) if piece.ditch]
    lines = [
        (piece.feature, lines_of[id(piece.feature)])
        for _, piece in members if id(piece.feature) in lines_of
    ]
    if not lines:
        return None, None, None, len(members)
    margin, shoulder = ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M
    inner, floor, outer = ROAD_DITCH_INNER_M, ROAD_DITCH_BOTTOM_M, ROAD_DITCH_OUTER_M
    total = inner + floor + outer
    draw_px = {
        id(piece.feature): 2 * (half_width_px(piece.width, cell_size_m, margin + total) + 1) + 1
        for _, piece in members
    }
    near = _draw(shape, lines, lambda f: draw_px[id(f)])
    # Where the ditch may not be cut at all the cell is left to the beds.
    if keep is not None:
        near &= keep > 0
    if allowed is not None:
        near &= allowed > 0
    owner = np.full(shape, -1, dtype=np.int32)
    cut = np.zeros(shape, dtype=bool)
    crossing = np.zeros(shape, dtype=bool)
    if not near.any():
        return owner, cut, crossing, len(members)

    valid = [piece.valid for _, piece in members]
    sx = np.concatenate([piece.x[v] for (_, piece), v in zip(members, valid)])
    sz = np.concatenate([piece.z[v] for (_, piece), v in zip(members, valid)])
    heights = np.concatenate([piece.profile[v] for (_, piece), v in zip(members, valid)])
    ditch_depth = np.concatenate([
        _ditch_depth(piece, work, size)[v] for (_, piece), v in zip(members, valid)
    ])
    flat_half = np.concatenate([
        np.full(int(v.sum()), piece.width / 2.0 + margin) for (_, piece), v in zip(members, valid)
    ])
    owner_of = np.concatenate([
        np.full(int(v.sum()), index, dtype=np.int32) for (index, _), v in zip(members, valid)
    ])
    entrances = [_crossings(piece) for _, piece in members]
    open_left = np.concatenate([left[v] for (left, _), v in zip(entrances, valid)])
    open_right = np.concatenate([right[v] for (_, right), v in zip(entrances, valid)])
    joined = np.concatenate([np.append(np.diff(np.flatnonzero(v)) == 1, False) for v in valid])
    # The last station of each stretch of road, and the way out of it: past
    # the end of a road the ditch stops, instead of wrapping round it.
    follows = np.concatenate([[False], joined[:-1]])
    end_x = np.zeros(len(sx))
    end_z = np.zeros(len(sx))
    for ends, step in ((~joined & follows, -1), (joined & ~follows, 1)):
        at = np.flatnonzero(ends)
        dx, dz = sx[at] - sx[at + step], sz[at] - sz[at + step]
        length = np.hypot(dx, dz)
        length[length == 0.0] = 1.0
        end_x[at], end_z[at] = dx / length, dz / length
    # The way along the road at each station, for which side a cell lies on.
    along_x = np.zeros(len(sx))
    along_z = np.zeros(len(sx))
    nxt = np.flatnonzero(joined)
    along_x[nxt], along_z[nxt] = sx[nxt + 1] - sx[nxt], sz[nxt + 1] - sz[nxt]
    last = np.flatnonzero(~joined & follows)
    along_x[last], along_z[last] = sx[last] - sx[last - 1], sz[last] - sz[last - 1]
    tree = cKDTree(np.column_stack([sx, sz]))
    reach = float(flat_half.max()) + total
    slope_span = ROAD_DITCH_SLOPE_NONE - ROAD_DITCH_SLOPE_FULL

    for top in range(0, rows, _BAND_ROWS):
        band = slice(top, min(top + _BAND_ROWS, rows))
        rr, cc = _cells(near[band])
        if not rr.size:
            continue
        rr += top
        points = np.column_stack([
            cc * (width_m / (cols - 1)),
            ((rows - 1) - rr) * (depth_m / (rows - 1)),
        ])
        dist, station = tree.query(points, distance_upper_bound=reach, workers=-1)
        hit = np.isfinite(dist)
        if not hit.any():
            continue
        rr, cc, station = rr[hit], cc[hit], station[hit]
        dist, bed = _project(points[hit], station, sx, sz, heights, joined)
        half = flat_half[station]
        out = dist - half
        zone = (out > 0.0) & (out < total)
        if not zone.any():
            continue
        rr, cc, station = rr[zone], cc[zone], station[zone]
        dist, bed, half, out = dist[zone], bed[zone], half[zone], out[zone]
        ground = work[rr, cc].astype(np.float64)

        # The bed's own shoulder, exactly as the tier loop would lay it.
        strength = np.clip((half + shoulder - dist) / shoulder, 0.0, 1.0)
        depth = np.ones(len(rr))
        if keep is not None:
            held = keep[rr, cc].astype(np.float64)
            strength *= held
            depth *= held
        if apron is not None:
            off = apron[rr, cc]
            strength[off] = 0.0
            depth[off] = 0.0
        if allowed is not None:
            depth *= allowed[rr, cc]
        past = (points[hit][zone][:, 0] - sx[station]) * end_x[station] + (
            points[hit][zone][:, 1] - sz[station]
        ) * end_z[station]
        depth *= np.clip(1.0 - past / inner, 0.0, 1.0)
        # Field and forest entrances: left of the road is where the way
        # along it turns anticlockwise to the cell.
        here = points[hit][zone]
        left = (
            along_x[station] * (here[:, 1] - sz[station])
            - along_z[station] * (here[:, 0] - sx[station])
        ) > 0.0
        opening = np.where(left, open_left[station], open_right[station])
        # The crossing itself is kept clear too (no tree on the way in).
        crossing[rr[opening < 1.0], cc[opening < 1.0]] = True
        depth *= opening
        # The cross slope, as the natural ground beside the road against the
        # road: constant across a plane, so the ditch does not thin out
        # towards its outer edge.
        slope = np.abs(ground - bed) / dist
        depth *= np.clip((ROAD_DITCH_SLOPE_NONE - slope) / slope_span, 0.0, 1.0)

        blend = ground + (bed - ground) * strength
        low = np.minimum(bed, ground) - ditch_depth[station]
        ditch = np.where(
            out < inner,
            bed + (low - bed) * (out / inner),
            np.where(
                out < inner + floor,
                low,
                low + (ground - low) * ((out - inner - floor) / outer),
            ),
        )
        # A cell with no ditch at all is left to the tier loop, which lays
        # the shoulder bit for bit as it would without ditches.
        dug = depth > 0.0
        rr, cc, station = rr[dug], cc[dug], station[dug]
        blend, ditch, depth = blend[dug], ditch[dug], depth[dug]
        final = blend + (ditch - blend) * depth
        work[rr, cc] = final.astype(np.float32)
        owner[rr, cc] = owner_of[station]
        touched[rr, cc] = True
        cut[rr, cc] = (blend - final) >= ROAD_DITCH_MIN_CUT_M
    return owner, cut, crossing, len(members)


def _cut_field_ditches(work, lines, keep, apron, allowed, size, cell_size_m, touched,
                       stations: Optional[dict] = None, smoothed: Optional[dict] = None):
    """Cut a ditch along each of ``lines`` (#488, ``field_ditches``: shapely
    LineStrings in local terrain metres) into ``work``, after the road ditches
    and before any bed, so a bed laid afterwards fills it where a road
    crosses it, and it meets a road ditch by the lower of the two.

    The profile across is the road ditch's, centred on the line: a bottom
    ``ROAD_DITCH_BOTTOM_M`` wide, ``FIELD_DITCH_DEPTH_M`` below the natural
    ground smoothed along the line (``FIELD_DITCH_SMOOTH_M``), and a slope of
    ``ROAD_DITCH_OUTER_M`` up to the ground at each side. Nothing is ever
    raised. Water and its feather (``keep``), a building's apron, urban land
    and the ground near buildings (``allowed``, which fades it out over
    ``ROAD_DITCH_FADE_M``) take the depth away, in proportion, as they do
    from a road ditch.

    ``stations`` (``BedRelay.field_points``): the points along each line,
    by its place in ``lines``, kept for the next lay of the same lines; they
    are the line's own, whatever the ground is.

    ``smoothed`` (``BedRelay.field_low``): per line, the ground read at its
    points, as bytes, and the ditch's bottom smoothed from it. The bottom is
    that ground's and the line's length and nothing else, so the next lay
    takes it over where it reads the very same ground (the road ditches
    stop at other aprons, most lines are nowhere near one), and smooths
    again where it does not.

    Returns the cells cut at least ``ROAD_DITCH_MIN_CUT_M`` (``None``
    without a line).
    """
    from config.field_ditches import (
        FIELD_DITCH_DEPTH_M, FIELD_DITCH_SMOOTH_M, FIELD_DITCH_STATION_M,
    )

    shape = work.shape
    rows, cols = shape
    width_m, depth_m = size
    along_lines = []
    for index, line in enumerate(lines or []):
        length = float(line.length)
        if length <= 0.0:
            continue
        n = max(2, int(math.ceil(length / FIELD_DITCH_STATION_M)) + 1)
        pts = stations.get(index) if stations is not None else None
        if pts is None:
            along = np.linspace(0.0, length, n)
            pts = np.array([line.interpolate(a).coords[0] for a in along], dtype=np.float64)
            if stations is not None:
                pts.setflags(write=False)
                stations[index] = pts
        along_lines.append((index, length, n, pts))
    # The ground at every line's points in one reading: each point's height
    # is its own cell's, whichever points are read with it.
    every = np.concatenate([pts for _, _, _, pts in along_lines]) if along_lines else np.zeros((0, 2))
    read = sample_surface_local(work, every[:, 0], every[:, 1], size)
    sx, sz, low = [], [], []
    start = 0
    for index, length, n, pts in along_lines:
        ground = read[start:start + len(pts)]
        start += len(pts)
        raw = ground.tobytes() if smoothed is not None else None
        held = smoothed.get(index) if smoothed is not None else None
        if held is not None and held[0] == raw:
            bottom = held[1]
        else:
            ok = np.isfinite(ground)
            bottom = None
            if ok.any():
                ground = np.where(ok, ground, np.nanmean(ground[ok]))
                step = length / (n - 1)
                ground = ndimage.gaussian_filter1d(ground, FIELD_DITCH_SMOOTH_M / step, mode="nearest")
                bottom = ground - FIELD_DITCH_DEPTH_M
            if smoothed is not None:
                if bottom is not None:
                    bottom.setflags(write=False)
                smoothed[index] = (raw, bottom)
        if bottom is None:
            continue
        sx.append(pts[:, 0])
        sz.append(pts[:, 1])
        low.append(bottom)
    if not sx:
        return None
    sx, sz, low = np.concatenate(sx), np.concatenate(sz), np.concatenate(low)
    floor, wall = ROAD_DITCH_BOTTOM_M / 2.0, ROAD_DITCH_OUTER_M
    reach = floor + wall
    # The cells near a station, then each one's distance to the nearest.
    near = np.zeros(shape, dtype=bool)
    col = np.rint(sx / width_m * (cols - 1)).astype(np.int64)
    row = np.rint((rows - 1) - sz / depth_m * (rows - 1)).astype(np.int64)
    inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    near[row[inside], col[inside]] = True
    near = ndimage.binary_dilation(near, iterations=int(math.ceil(reach / cell_size_m)) + 1)
    if keep is not None:
        near &= keep > 0
    if allowed is not None:
        near &= allowed > 0
    if apron is not None:
        near &= ~apron
    cut = np.zeros(shape, dtype=bool)
    if not near.any():
        return cut
    tree = cKDTree(np.column_stack([sx, sz]))
    for top in range(0, rows, _BAND_ROWS):
        band = slice(top, min(top + _BAND_ROWS, rows))
        rr, cc = _cells(near[band])
        if not rr.size:
            continue
        rr += top
        points = np.column_stack([
            cc * (width_m / (cols - 1)),
            ((rows - 1) - rr) * (depth_m / (rows - 1)),
        ])
        dist, station = tree.query(points, distance_upper_bound=reach, workers=-1)
        hit = np.isfinite(dist)
        if not hit.any():
            continue
        rr, cc, station, dist = rr[hit], cc[hit], station[hit], dist[hit]
        ground = work[rr, cc].astype(np.float64)
        bottom = low[station]
        target = np.where(dist <= floor, bottom, bottom + (ground - bottom) * ((dist - floor) / wall))
        target = np.minimum(target, ground)
        depth = np.ones(len(rr))
        if keep is not None:
            depth *= keep[rr, cc]
        if allowed is not None:
            depth *= allowed[rr, cc]
        final = ground + (target - ground) * depth
        dug = final < ground
        rr, cc, final, ground = rr[dug], cc[dug], final[dug], ground[dug]
        work[rr, cc] = final.astype(np.float32)
        touched[rr, cc] = True
        cut[rr, cc] = (ground - final) >= ROAD_DITCH_MIN_CUT_M
    return cut


def _keep_off(protect_mask, cell_size_m) -> Optional[np.ndarray]:
    """How much of the bed each cell takes near water: 0 on the water and
    ``ROAD_BED_WATER_FEATHER_M`` round it, fading in over two more cells,
    1 elsewhere. ``None`` without water."""
    if protect_mask is None or not protect_mask.any():
        return None
    feather_px = max(1, math.ceil(ROAD_BED_WATER_FEATHER_M / cell_size_m))
    fade = 2

    def feather(mask):
        water = mask.astype(bool)
        if not water.any():
            return np.ones(water.shape, dtype=np.float32)
        grown = ndimage.binary_dilation(water, iterations=feather_px)
        keep = np.where(grown, np.float32(0.0), np.float32(1.0))
        for step in range(1, fade + 1):
            wider = ndimage.binary_dilation(grown)
            keep[wider & ~grown] = step / (fade + 1.0)
            grown = wider
        return keep

    # A cell's share depends on the water within ``feather_px + fade`` cells
    # of it: tile by tile, side by side (services.utils.tiles).
    return map_tiles(feather, feather_px + fade, protect_mask, dtype=np.float32)


# The held stations are taken a block of this many cells at a time.
_ABUTMENT_BLOCK = 128


def _open_abutments(lay, protect_mask, pieces, shape, size, cell_size_m):
    """``lay`` with the bed at full strength round the stations a bridge's
    approach is held on (#375): a bridge's end is on the bank, where the bed
    otherwise fades out, and the road would dip to the water's edge just
    short of the deck. The water itself stays as it is.

    Round a station means within ``r_px`` steps of it (a binary dilation of
    that many iterations). The stations are a few cells at each bridge, so
    each block of them is grown in its own window, ``r_px`` cells wider than
    the block's stations: nothing grows further than that, and what grows
    from several cells is what grows from each of them, put together. The
    whole map was grown before, ten times over, for those few cells (2 s a
    lay on a 16 km map)."""
    if lay is None:
        return lay
    held = [p for p in pieces if p.abutment is not None and p.abutment.any()]
    if not held:
        return lay
    rows, cols = shape
    width_m, depth_m = size
    seeds: dict[int, list] = {}
    for piece in held:
        reach = piece.width / 2.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M
        r_px = int(math.ceil(reach / cell_size_m))
        col = np.rint(piece.x[piece.abutment] / width_m * (cols - 1)).astype(np.intp)
        row = np.rint((rows - 1) - piece.z[piece.abutment] / depth_m * (rows - 1)).astype(np.intp)
        ok = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
        seeds.setdefault(r_px, []).append((row[ok], col[ok]))
    opened = lay.copy()
    for r_px, cells in seeds.items():
        row = np.concatenate([r for r, _ in cells])
        col = np.concatenate([c for _, c in cells])
        if not row.size:
            continue
        block = (row // _ABUTMENT_BLOCK) * (cols // _ABUTMENT_BLOCK + 1) + col // _ABUTMENT_BLOCK
        order = np.argsort(block, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(block[order])) + 1):
            r, c = row[group], col[group]
            r0, r1 = max(int(r.min()) - r_px, 0), min(int(r.max()) + r_px + 1, rows)
            c0, c1 = max(int(c.min()) - r_px, 0), min(int(c.max()) + r_px + 1, cols)
            mark = np.zeros((r1 - r0, c1 - c0), dtype=bool)
            mark[r - r0, c - c0] = True
            if r_px:
                mark = ndimage.binary_dilation(mark, iterations=r_px)
            if protect_mask is not None:
                mark &= ~protect_mask[r0:r1, c0:c1].astype(bool)
            opened[r0:r1, c0:c1][mark] = 1.0
    return opened


# #824: a road keeps its level bed under the track where the two lines meet.
# The strips they share there reach this far from the point where they cross:
# half of both widths, over the sine of the angle between them (at least this
# one: a road that crosses at 10 degrees is beside the line, not across it).
_RAIL_CROSSING_MIN_SIN = 0.35


def _structure_lines(road_features, transformer) -> list[tuple[np.ndarray, float]]:
    """The roads that have no bed of their own, on a bridge or in a tunnel,
    as ``(points, built width)`` in the terrain's metres."""
    out = []
    for feature in (road_features or {}).get("features") or []:
        geom, props = feature.get("geometry") or {}, feature.get("properties") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") != "LineString" or len(coords) < 2 or not _is_structure(props):
            continue
        width = None if _rail_width_m(feature) is not None else _built_width_m(feature)
        if width is not None:
            arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
            out.append((np.column_stack(transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])), width))
    return out


def _rail_meets(rails: list[_Piece], roads: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Where a road's level bed may keep its height inside the top of a rail
    bed (#824): ``(points, radii)``, terrain-local.

    * where the centre lines cross, with or without a shared point (a street
      over a removed track). ``roads``, ``(points, width)``, hold the tunnels
      and bridges too: the road's own bed runs up to the mouth beside the
      rails, and filling it closed the underpass (Støren);
    * at the ends of a rail bed that no other rail bed carries on from, a
      bridge or a tunnel: the road there passes under the line.
    """
    from shapely import STRtree, get_parts
    from shapely.geometry import LineString

    points, radii = [], []
    rails = [p for p in rails if len(p.s) > 1 and p.valid.any()]
    if not rails or not roads:
        return np.zeros((0, 2)), np.zeros(0)
    lines = [LineString(at) for at, _ in roads]
    tree = STRtree(lines)
    widest = max(width for _, width in roads) / 2.0 + ROAD_BED_MARGIN_M

    def heading(line, at):
        s = line.project(at)
        a, b = line.interpolate(max(s - 2.0, 0.0)), line.interpolate(s + 2.0)
        return np.array([b.x - a.x, b.y - a.y]) / max(a.distance(b), 1e-9)

    ends, beds = [], []
    for index, rail in enumerate(rails):
        half = rail.width / 2.0 + RAIL_BED_MARGIN_M
        line = LineString(np.column_stack([rail.x, rail.z]))
        for k in tree.query(line, predicate="intersects"):
            road, width = lines[int(k)], roads[int(k)][1]
            # An overlap (a track in a street) counts along its whole length.
            for part in get_parts(line.intersection(road)):
                steps = max(int(part.length // 5.0), 1) if part.length else 0
                for at in ([part.interpolate(i / steps, normalized=True) for i in range(steps + 1)]
                           if steps else [part]):
                    (ax, az), (bx, bz) = heading(line, at), heading(road, at)
                    sin = max(abs(ax * bz - az * bx), _RAIL_CROSSING_MIN_SIN)
                    points.append((at.x, at.y))
                    radii.append((half + width / 2.0 + ROAD_BED_MARGIN_M) / sin)
        valid = np.concatenate([[False], rail.valid, [False]])
        for k in np.flatnonzero(rail.valid & (~valid[:-2] | ~valid[2:])):
            ends.append((float(rail.x[k]), float(rail.z[k]), index, half))
        beds.append(np.column_stack([rail.x[rail.valid], rail.z[rail.valid]]))
    owner = np.repeat(np.arange(len(beds)), [len(b) for b in beds])
    bed_tree = cKDTree(np.concatenate(beds))
    for x, z, index, half in ends:
        if any(owner[k] != index for k in bed_tree.query_ball_point((x, z), 1.0)):
            continue
        points.append((x, z))
        radii.append(half + widest)
    return np.asarray(points, dtype=np.float64).reshape(-1, 2), np.asarray(radii, dtype=np.float64)


def _within(points: np.ndarray, meets: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Which ``points`` lie inside one of the circles of ``_rail_meets``."""
    centres, radii = meets
    inside = np.zeros(len(points), dtype=bool)
    if not len(points) or not len(centres):
        return inside
    low, high = points.min(axis=0), points.max(axis=0)
    near = ((centres + radii[:, None] >= low) & (centres - radii[:, None] <= high)).all(axis=1)
    for (x, z), radius in zip(centres[near], radii[near]):
        inside |= np.hypot(points[:, 0] - x, points[:, 1] - z) <= radius
    return inside


def _lay_rail_tier(
    work, members, lines, built, shape, size, cell_size_m, lay, apron, flat, rail,
):
    """Lay the bed of the railway pieces ``members`` (one kind and width,
    #355) into ``work``.

    Level across the top (``built`` wide, plus ``RAIL_BED_MARGIN_M``) at the
    height of the nearest point of the centre line; beyond it a side slope of
    1 in ``RAIL_BED_SIDE_SLOPE`` down to the ground (an embankment) or up to
    it (a cutting), for at most ``RAIL_BED_SLOPE_REACH_M``. The ground the
    slope meets is left as it is. A road's level bed, or a track's laid
    before, is not buried under a slope, which stops at it. The top itself is
    level across its whole width: a road beside the line gives way to it
    (#824), and keeps its height under the track only where the two meet.

    ``rail`` holds the rasters the tier writes into: ``flat`` (the top) and
    ``touched`` (every cell it changed). ``rail["meets"]``: ``_rail_meets``.
    """
    rows, cols = shape
    width_m, depth_m = size
    flat_half = built / 2.0 + RAIL_BED_MARGIN_M
    reach = flat_half + RAIL_BED_SLOPE_REACH_M
    draw_px = 2 * (half_width_px(built, cell_size_m, RAIL_BED_MARGIN_M + RAIL_BED_SLOPE_REACH_M) + 1) + 1
    near = _draw(shape, lines, lambda f: draw_px)
    if lay is not None:
        near &= lay > 0
    if not near.any():
        return
    valid = [m.valid for m in members]
    sx = np.concatenate([m.x[v] for m, v in zip(members, valid)])
    sz = np.concatenate([m.z[v] for m, v in zip(members, valid)])
    heights = np.concatenate([m.profile[v] for m, v in zip(members, valid)])
    joined = np.concatenate([np.append(np.diff(np.flatnonzero(v)) == 1, False) for v in valid])
    # An old line without track gives way to a road all along it.
    gives_way = np.concatenate([
        np.full(int(v.sum()), (m.feature.get("properties") or {}).get("rail_kind") == RAIL_KIND_BED)
        for m, v in zip(members, valid)
    ])
    tree = cKDTree(np.column_stack([sx, sz]))
    for top in range(0, rows, _BAND_ROWS):
        band = slice(top, min(top + _BAND_ROWS, rows))
        rr, cc = _cells(near[band])
        if not rr.size:
            continue
        rr += top
        points = np.column_stack([
            cc * (width_m / (cols - 1)),
            ((rows - 1) - rr) * (depth_m / (rows - 1)),
        ])
        dist, station = tree.query(points, distance_upper_bound=reach, workers=-1)
        hit = np.isfinite(dist)
        if not hit.any():
            continue
        rr, cc, station = rr[hit], cc[hit], station[hit]
        dist, bed = _project(points[hit], station, sx, sz, heights, joined)
        ground = work[rr, cc].astype(np.float64)
        out = dist - flat_half
        rise = np.maximum(out, 0.0) / RAIL_BED_SIDE_SLOPE
        target = np.where(
            ground < bed, np.maximum(ground, bed - rise), np.minimum(ground, bed + rise),
        )
        strength = np.ones(len(rr))
        level = out <= 0.0
        if lay is not None:
            held = lay[rr, cc].astype(np.float64)
            strength *= held
            level &= held >= 1.0
        if apron is not None:
            off = apron[rr, cc]
            strength[off] = 0.0
            level &= ~off
        # A road's level bed keeps its height under the track where the two
        # meet: at a level crossing they are at one height already, and a
        # road that crosses without a shared point (a street over a removed
        # track) is not given the track's. A road that only runs beside the
        # line keeps its own outside the top (#824: Ringebu's trunk road had
        # half of it, 1.2 m higher). A track laid before keeps its height
        # beside this one's top: the slope stops at it.
        kept = flat[rr, cc]
        inside = np.flatnonzero(kept & (out <= 0.0) & ~gives_way[station])
        kept[inside] = _within(points[hit][inside], rail["meets"])
        kept |= rail["flat"][rr, cc] & (out > 0.0)
        strength[kept] = 0.0
        level &= ~kept
        final = ground + (target - ground) * strength
        changed = final != ground
        rr_c, cc_c = rr[changed], cc[changed]
        work[rr_c, cc_c] = final[changed].astype(np.float32)
        rail["touched"][rr_c, cc_c] = True
        rail["flat"][rr[level], cc[level]] = True


def _rail_stats(rails, roads, cells, before, after) -> dict:
    """The railway bed's numbers (#355), and its rasters: ``flat`` (the top
    of the bed, where the ballast lies) and ``touched`` (every cell the bed
    or its slopes changed), which the caller pops."""
    touched = cells["touched"]
    change = after[touched].astype(np.float64) - before[touched].astype(np.float64)
    grades = [
        np.abs(np.gradient(p.profile[p.valid], p.s[p.valid]))
        for p in rails if int(p.valid.sum()) > 1
    ]
    grade = np.concatenate(grades) if grades else np.zeros(0)
    centre = np.abs(np.concatenate([(p.profile - p.natural)[p.valid & (p.weight >= 1.0)] for p in rails]))
    # Level crossings: points of the network a railway shares with a road.
    rail_points = {
        (round(float(c[0]), 7), round(float(c[1]), 7))
        for p in rails for c in p.feature["geometry"]["coordinates"]
    }
    road_points = {
        (round(float(c[0]), 7), round(float(c[1]), 7))
        for p in roads for c in p.feature["geometry"]["coordinates"]
    }
    # Where water crosses the line with no bridge mapped: the bed keeps off
    # it (a stream is not dammed), so the embankment has a gap there.
    water_gaps = 0
    for p in rails:
        wet = p.weight < 1.0
        inside = np.flatnonzero(~wet)
        if inside.size < 2:
            continue
        between = wet[inside[0]:inside[-1] + 1]
        water_gaps += int(np.count_nonzero(between[1:] & ~between[:-1]))
    return {
        "pieces": len(rails),
        "water_gaps": water_gaps,
        # Along the stations on the terrain, not the whole chained piece.
        "km": round(sum(
            float(p.valid.sum()) * float(p.s[1] - p.s[0]) for p in rails if len(p.s) > 1
        ) / 1000.0, 2),
        "level_crossings_joined": len(rail_points & road_points),
        "cells_levelled": int(cells["flat"].sum()),
        "cells_changed": int((np.abs(change) > 0.005).sum()),
        "max_cut_m": float(max(0.0, -change.min())) if change.size else 0.0,
        "max_fill_m": float(max(0.0, change.max())) if change.size else 0.0,
        "max_grade": float(grade.max()) if grade.size else 0.0,
        "p99_grade": float(np.percentile(grade, 99)) if grade.size else 0.0,
        "centreline_max_change_m": float(centre.max()) if centre.size else 0.0,
        "centreline_p95_change_m": float(np.percentile(centre, 95)) if centre.size else 0.0,
        "flat": cells["flat"],
        "touched": touched,
    }


def reshaped_ground(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The cells the bed step moved by more than ``ROAD_BED_RESHAPED_MIN_M``:
    the bed, its shoulders, the ditches and the fills (#434). The surface
    masks paint no slope rock there; these are earthworks, not cliffs."""
    from config.roads import ROAD_BED_RESHAPED_MIN_M

    return np.abs(np.asarray(after) - np.asarray(before)) > ROAD_BED_RESHAPED_MIN_M


class BedRelay:
    """What one lay of the bed hands to the next.

    ``heightmap_generator._lay_road_bed`` lays the bed, asks which buildings
    it harms, and lays it again round them, up to four times. Between those
    lays only ``building_masks`` differs: the terrain, the roads, the water,
    the masks and the lists are the same objects. Most of a lay never reads
    the buildings, and was worked out again from the same inputs each time
    (on a 16 km map 50 s a lay, five lays).

    Carried, and from which inputs (none of them the buildings):

    * ``keep``, ``lay`` before the abutments, ``water``, ``dry``: from
      ``protect_mask``, ``open_mask`` and the cell size.
    * the pieces as ``_pieces``, ``_pin_rails_at_crossings`` and
      ``_join_at_junctions`` leave them, with ``counts`` and the number of
      junctions: from the roads, the transformer, the terrain, ``keep``,
      ``lay``, ``water``, and of the bridge plans only which ways ride on a
      deck (``path_fords.on_the_ground``: their OSM ids, which planning
      sets and nothing after it changes; ``_deck_ids`` is compared).
    * ``lines_of``, the ditch allowance and the path strips: from the
      pieces' lines, widths and kinds, ``no_ditch_mask`` and whether there
      are field ditches.
    * the entrances and way crossings: from the pieces' lines and widths.
    * the stations along each field ditch (``_cut_field_ditches``): from
      the lines.
    * each field ditch's smoothed bottom (``field_low``): from the ground
      read at its stations, and kept with that ground's bytes: a later lay
      takes it over only where it reads the same ground to the bit.
    * where the cells under a deck lie against the road or railway passing
      under it (``decks``, ``road_bridges._cut_for_what_passes_under``):
      from those cells and the two lines, and kept under their very bytes,
      so a deck seated otherwise by a later lay is worked out afresh.

    Not carried, because it reads what a lay changes: ``seat_bridges``
    writes the plans and the approaches' profiles and reads the plans as the
    lay before left them (the spans' order, the deck beside it), so every
    lay seats them again; with it ``_open_abutments`` and ``shape_fords``,
    the ditches (they stop at an apron), the beds and the cut under the
    decks.

    ``seat_bridges`` and ``shape_fords`` write a piece's ``profile``,
    ``valid`` and ``abutment``. Each lay gets its own copies of the first
    two as the junctions left them, and no abutment; every other array of a
    piece, and the rasters here, are read-only, so a write that slipped in
    would fail rather than reach the next lay.

    Made and thrown away by the caller, one per series of lays: nothing
    here outlives ``_lay_road_bed``.
    """

    def __init__(self):
        self.inputs = None
        self.base = None
        self.ground = None
        self.entrances = None
        self.field_points: dict[int, np.ndarray] = {}
        self.field_low: dict[int, tuple] = {}
        self.decks: dict = {}
        # How many lays read the base from here (for the tests).
        self.reused = 0

    def same(self, inputs: tuple) -> bool:
        """Whether ``inputs`` are the objects this relay was filled from."""
        mine = self.inputs
        return mine is not None and len(mine) == len(inputs) and all(
            (a is b) if not isinstance(a, (int, float, tuple)) else (a == b)
            for a, b in zip(mine, inputs)
        )

    def start(self, inputs: tuple) -> None:
        self.inputs = inputs
        self.base = self.ground = self.entrances = None
        self.field_points = {}
        self.field_low = {}
        self.decks = {}


def _deck_ids(bridges) -> tuple:
    """What ``path_fords.on_the_ground`` reads of the bridge plans."""
    return tuple(
        (tuple(plan.osm_ids), tuple(plan.shared_ids)) for plan in bridges or ()
    )


def _read_only(*arrays) -> None:
    for array in arrays:
        if isinstance(array, np.ndarray):
            array.setflags(write=False)


def build_road_bed(
    elevation: np.ndarray,
    road_features: Optional[dict],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
    building_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
    no_ditch_mask: Optional[np.ndarray] = None,
    open_mask: Optional[np.ndarray] = None,
    bridges: Optional[list] = None,
    field_ditches: Optional[list] = None,
    fords: Optional[list] = None,
    relay: Optional[BedRelay] = None,
) -> tuple[np.ndarray, Optional[dict]]:
    """Level the ground under the roads of ``road_features``.

    Args:
        elevation: the terrain raster, north-up, one value per vertex.
        road_features: classified roads in WGS84
            (``road_processor.build_network`` or ``classify_road_features``).
            Roads that meet must share a coordinate there, as they do after
            ``build_network``.
        transformer: the terrain's ``CoordinateTransformer``.
        cell_size_m: metres per raster cell.
        protect_mask: cells that keep their height whatever runs over them
            (water). The bed stays ``ROAD_BED_WATER_FEATHER_M`` away from
            them and fades in after that; a road that runs along the water
            (not across it) keeps its bed on its own carriageway and margin
            all the same, off the water itself (#711).
        building_masks: ``building_pads.building_ground_masks``: the ground
            under the buildings, and that plus their aprons. A building keeps
            the ground it stands on. Every road is level across its whole
            bed up to the building itself, and only its shoulder stops at
            the apron: the plot is then levelled from natural ground, and
            meets the road in a bank. (Before #722 a driveway, a track or a
            path kept off the whole apron, for the plot's pad to level it
            with the plot; since #712 no pad touches a built road.)
        no_ditch_mask: cells where no ditch is cut (#332): urban land, the
            ground near buildings. A ditch fades out towards them over
            ``ROAD_DITCH_FADE_M``. Only roads stamped ``ROAD_DITCH_PROP``
            get a ditch at all.
        open_mask: cells of ``protect_mask`` the bed is laid over all the
            same: the small streams under a road (#336,
            ``stream_crossings``), where the road runs on, on an embankment,
            and a pipe takes the water. The road's height along itself is
            still read from the dry ground either side (``protect_mask``),
            so it bridges the stream instead of dipping into it.
        bridges: ``road_bridges.plan_bridges`` plans (#375). Their heights
            are set here (``road_bridges.seat_bridges``) from the roads that
            arrive at them, after the junctions are joined, and those roads
            are held on the deck's line under its overhang, so the bed meets
            the deck. ``stats["bridges"]`` holds the numbers.
        field_ditches: the ditches between crop fields (#488,
            ``field_ditches.plan_field_ditches``' ``lines``), cut after the
            road ditches and before any bed (``_cut_field_ditches``), kept
            off water, buildings and urban land as a road ditch is
            (``no_ditch_mask``). ``stats["field_ditch"]`` is the cells cut
            and not filled again by a bed, to pop like ``ditch``.
        fords: ``path_fords.find_path_fords`` records (#668): where a path
            goes through a small stream. With a list (an empty one too), a
            bridge way that gets no deck (``path_fords.on_the_ground``) is a
            way on the ground and gets a bed, and each ford is shaped
            (``path_fords.shape_fords``): the path's own bed is laid through
            the water at the carved bed's height, down ramps from the banks.
            ``stats["fords"]`` holds the numbers, and ``records`` to pop.
            ``None``: as before #668.
        relay: a ``BedRelay`` of the caller's, when it lays the bed more
            than once with only ``building_masks`` changed: what does not
            read the buildings is worked out on the first lay and read from
            the relay after that. The result is the one without it.

    Returns ``(elevation, stats)``. ``stats`` is ``None`` when there was
    nothing to do, and then ``elevation`` is the array that was passed in.
    ``stats["flat"]`` and ``stats["street_flat"]`` are boolean rasters of the
    cells that now carry a road's height (all roads / streets only), and
    ``stats["ditch"]`` the cells a ditch was cut into and the entrances
    across it, which the forests keep off (``None`` without a ditch), and
    ``stats["entrances"]`` the entrances as ``_entrances`` describes them;
    the caller pops them before the stats go anywhere.

    Railways (#355): a feature carrying ``RAIL_BED_WIDTH_PROP``
    (``railways.bed_features``) is a railway piece. It ranks above every
    road, so a road that shares a point with it (a level crossing) is brought
    to its height there and eased back over ``ROAD_BED_JUNCTION_BLEND_M``,
    and it is laid last with its own cross section (``_lay_rail_tier``).
    With any railway piece, ``stats["rail"]`` holds its numbers and two more
    rasters to pop (``_rail_stats``); ``stats["roads"]`` and the centre-line
    numbers count the roads only. Without one, nothing here differs.
    """
    shape = elevation.shape
    rows, cols = shape
    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return elevation, None
    width_m, depth_m = size

    if relay is not None:
        inputs = (
            elevation, road_features, transformer, float(cell_size_m), protect_mask,
            no_ditch_mask, open_mask, bridges, field_ditches, fords, _deck_ids(bridges),
        )
        if not relay.same(inputs):
            relay.start(inputs)
    carried = relay.base if relay is not None else None

    under = apron = None
    if building_masks is not None:
        under, apron = building_masks
        if under.shape != shape or apron.shape != shape or not apron.any():
            under = apron = None

    if carried is not None:
        keep, lay, water, dry, pieces, own, counts, junctions = carried
        for piece, (profile, valid) in zip(pieces, own):
            piece.profile = profile.copy()
            piece.valid = valid.copy()
            piece.abutment = None
        relay.reused += 1
    else:
        # Water and its banks: the bed has no strength there, takes no height
        # from there, and fades in over the next cells.
        keep = _keep_off(protect_mask, cell_size_m)
        # Where the bed is laid: the same, less the stream crossings (#336).
        lay = keep
        if keep is not None and open_mask is not None and open_mask.any():
            lay = _keep_off(protect_mask.astype(bool) & ~open_mask.astype(bool), cell_size_m)
            # #627 (D4): a narrow way's own bed over a stream, whole, and no
            # shoulder over the channel beside it (stream_crossings: 2).
            strip = np.asarray(open_mask) == 2
            if strip.any():
                lay = np.maximum(lay, strip.astype(lay.dtype))

        # --- 1. each road's height along itself --------------------------
        counts: dict[str, int] = {}
        on_ground = None
        if fords is not None:
            from services.path_fords import on_the_ground

            def on_ground(props):
                return on_the_ground(props, bridges)
        water = None if protect_mask is None else np.asarray(protect_mask) > 0
        dry = None if keep is None else ~water
        pieces = _pieces(
            road_features, transformer, elevation, keep, cell_size_m, counts, lay, on_ground,
            water=water,
        )
        if not pieces:
            return elevation, None
        if any(piece.rail for piece in pieces):
            _pin_rails_at_crossings(pieces)
        # #794: ways side by side on a quay share one height.
        lay, quays = raise_quay_ways(pieces, keep, lay, water, size, cell_size_m)
        if quays:
            counts["quays"] = quays
        junctions = _join_at_junctions(pieces)
        if relay is not None:
            # The pieces as the junctions left them; see BedRelay for what
            # is written after this and what is not.
            own = [(piece.profile.copy(), piece.valid.copy()) for piece in pieces]
            for piece in pieces:
                _read_only(
                    piece.s, piece.x, piece.z, piece.natural, piece.weight, piece.vertex_s,
                    piece.beside,
                )
            _read_only(keep, lay, water, dry)
            relay.base = (keep, lay, water, dry, pieces, own, counts, junctions)
    bridge_stats = None
    if bridges:
        from services.road_bridges import seat_bridges

        bridge_stats = seat_bridges(
            bridges, pieces, elevation, size, RAIL_KIND_BED, cell_size_m=cell_size_m)
        if any(piece.rail for piece in pieces):
            _pin_rails_at_crossings(pieces, seated=bridges)
        lay = _open_abutments(lay, protect_mask, pieces, shape, size, cell_size_m)
    # #668: a path's height through a small stream, after the junctions, so
    # nothing moves it again. ``ford_strip``: its own bed there, laid whole.
    ford_strip = ford_piece = ford_stats = None
    if fords is not None:
        from services.path_fords import shape_fords

        ford_strip, ford_piece, ford_stats = shape_fords(
            pieces, fords, elevation, protect_mask, size, cell_size_m,
        )

    # --- 2 and 3. the ground beside it ------------------------------------
    # One class and built width at a time, the least important first, so the
    # more important road is laid over the lesser one where they overlap.
    margin, shoulder = ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M
    work = elevation.astype(np.float32)
    flat = np.zeros(shape, dtype=bool)
    street_flat = np.zeros(shape, dtype=bool)
    # Every road's driven width, laid or not (#375: the cut round a bridge
    # deck keeps off a road where the bed fades out by the water too).
    core = np.zeros(shape, dtype=bool) if bridges else None
    touched = np.zeros(shape, dtype=bool)
    index_of = {id(piece): index for index, piece in enumerate(pieces)}

    # --- 2a. ditches, before any bed, so that every bed fills them ---------
    owner = cut = crossing = None
    ditch_roads = 0
    if relay is not None and relay.ground is not None:
        lines_of, allowed, path_strips = relay.ground
    else:
        lines_of = {
            id(feature): runs
            for feature, runs in road_pixel_lines(
                {"features": [piece.feature for piece in pieces]}, transformer, shape,
            )
        }
        allowed = (
            _ditch_allowance(no_ditch_mask, shape, cell_size_m)
            if field_ditches or any(piece.ditch for piece in pieces) else None
        )
        # #637: no ditch between a road and a foot or cycle path beside it.
        path_strips = _path_strips(pieces) if any(piece.ditch for piece in pieces) else []
        if path_strips:
            allowed = _strip_allowance(allowed, path_strips, shape, size, cell_size_m)
        if relay is not None:
            _read_only(allowed)
            relay.ground = (lines_of, allowed, path_strips)
    if any(piece.ditch for piece in pieces):
        owner, cut, crossing, ditch_roads = _cut_ditches(
            work, pieces, lines_of, keep, apron, allowed,
            size, cell_size_m, touched,
        )
    # --- 2b. ditches between fields (#488), after the road ditches ---------
    field_cut = None
    if field_ditches:
        field_cut = _cut_field_ditches(
            work, field_ditches, keep, apron, allowed,
            size, cell_size_m, touched,
            stations=relay.field_points if relay is not None else None,
            smoothed=relay.field_low if relay is not None else None,
        )
    tiers: dict[tuple[int, bool, float], list[_Piece]] = {}
    for piece in pieces:
        tiers.setdefault((piece.level, piece.street, piece.width), []).append(piece)
    rail_cells = None
    if any(piece.rail for piece in pieces):
        # #733: the rail bed alone runs on to the edge of the bank at a bridge.
        rail_lay = rail_bed.open_banks(lay, protect_mask, pieces, shape, size, cell_size_m)
        rail_cells = {
            "flat": np.zeros(shape, dtype=bool),
            "touched": np.zeros(shape, dtype=bool),
            "meets": _rail_meets(
                [p for p in pieces if p.rail],
                [(np.column_stack([p.x, p.z]), p.width) for p in pieces if not p.rail and len(p.s) > 1]
                + _structure_lines(road_features, transformer)),
        }
    band_rows = _band_rows(cols)
    # #729/#738: how far each cell lies outside the carriageway of the road
    # whose bed it carries (``_share``), in steps of ``_CLAIM_STEP_M``.
    claims = np.full(shape, _NO_CLAIM, dtype=np.uint8)
    branches = _branches(pieces)
    loose = _loose_ends(pieces)
    for (_, _, built), members in sorted(tiers.items()):
        flat_half = built / 2.0 + margin
        lines = [(m.feature, lines_of[id(m.feature)]) for m in members if id(m.feature) in lines_of]
        if not lines:
            continue
        if members[0].rail:
            # The railways rank above every road, so they come last.
            _lay_rail_tier(
                work, members, lines, built, shape, size, cell_size_m, rail_lay, apron,
                flat, rail_cells,
            )
            continue
        # A little wider than the bed can reach; the distance below decides.
        # Drawn, opened and searched a band of rows at a time (_BandDrawing).
        draw_px = 2 * (half_width_px(built, cell_size_m, margin + shoulder) + 1) + 1
        drawing = _BandDrawing(cols, lines, draw_px)
        fording = ford_strip is not None and any(ford_piece[index_of[id(m)]] for m in members)
        along = dry is not None and any(m.beside is not None for m in members)
        # #738: beds laid already that this road's own hold-off would leave on it.
        over_beds = dry is not None and bool(touched.any())
        cells_by_band = []
        for top in range(0, rows, band_rows):
            bottom = min(top + band_rows, rows)
            drawn = drawing.window(top, bottom)
            if drawn is None:
                continue
            near, left = drawn
            if lay is not None:
                band = (slice(top, bottom), slice(left, left + near.shape[1]))
                open_here = ((lay[band] > 0) | ford_strip[band]) if fording else (lay[band] > 0)
                near &= (open_here | dry[band]) if along else (
                    (open_here | (dry[band] & touched[band])) if over_beds else open_here
                )
            rr, cc = _cells(near)
            if rr.size:
                cells_by_band.append((rr + top, cc + left))
        del drawing
        if not cells_by_band:
            continue
        valid = [m.valid for m in members]
        sx = np.concatenate([m.x[v] for m, v in zip(members, valid)])
        sz = np.concatenate([m.z[v] for m, v in zip(members, valid)])
        tree = cKDTree(np.column_stack([sx, sz]))
        heights = np.concatenate([m.profile[v] for m, v in zip(members, valid)])
        is_street = np.concatenate([
            np.full(int(v.sum()), m.street, dtype=bool) for m, v in zip(members, valid)
        ])
        piece_at = np.concatenate([
            np.full(int(v.sum()), index_of[id(m)], dtype=np.int32) for m, v in zip(members, valid)
        ])
        # Whether the station after this one is the next one along the same
        # road: the stretch between them is then a piece of centre line.
        joined = np.concatenate([
            np.append(np.diff(np.flatnonzero(v)) == 1, False) for v in valid
        ])
        # #711: the stations that run along the water (``_pieces``).
        beside = np.concatenate([
            (m.beside[v] if m.beside is not None else np.zeros(int(v.sum()), dtype=bool))
            for m, v in zip(members, valid)
        ]) if along else None
        loose_here = np.concatenate([
            (loose[index_of[id(m)]][v] if loose[index_of[id(m)]] is not None else np.zeros(int(v.sum())))
            for m, v in zip(members, valid)
        ])
        crowded = _crowded(tree, sx, sz, piece_at, 2.0 * flat_half)
        for rr, cc in cells_by_band:
            points = np.column_stack([
                cc * (width_m / (cols - 1)),
                ((rows - 1) - rr) * (depth_m / (rows - 1)),
            ])
            dist, station = tree.query(
                points, distance_upper_bound=flat_half + shoulder, workers=-1,
            )
            hit = np.isfinite(dist)
            if not hit.any():
                continue
            rr, cc, station, points = rr[hit], cc[hit], station[hit], points[hit]
            dist, bed = _project(points, station, sx, sz, heights, joined)
            outside = np.maximum(dist - built / 2.0, 0.0)
            if crowded is not None:
                bed = _share_with_neighbour(
                    bed, outside, points, station, crowded, tree, piece_at,
                    sx, sz, heights, joined, built, branches,
                )
            strength = np.clip(
                (flat_half + shoulder - dist) / shoulder, 0.0, 1.0,
            ).astype(np.float32)
            level = strength >= 1.0
            if core is not None:
                core[rr[dist <= flat_half], cc[dist <= flat_half]] = True
            if lay is not None:
                held = lay[rr, cc]
                if beside is not None:
                    # #711: a road along the water has its bed on its own
                    # carriageway and margin, never on the water itself.
                    own = beside[station] & (dist <= flat_half) & dry[rr, cc]
                    held = np.where(own, np.float32(1.0), held)
                if over_beds:
                    # #738: held off by the water, a road on a quay had the
                    # margin of a lesser one above it over its carriageway.
                    back = touched[rr, cc] & dry[rr, cc] & (outside <= _FIRST_CLAIM_M)
                    held = np.where(back, np.float32(1.0), held)
                if fording:
                    # #668: a path's own bed through its ford, whole.
                    own_ford = ford_strip[rr, cc] & ford_piece[piece_at[station]] & (dist <= flat_half)
                    held = np.where(own_ford, np.float32(1.0), held)
                strength *= held
                level &= held >= 1.0
            if apron is not None:
                # Every road is level up to the building itself, and only its
                # shoulder stops at the apron. Before #722 a driveway, track
                # or path kept off the whole apron, for the plot's pad to
                # level it; since #712 no pad touches a built road, and such
                # a way stayed on natural ground beside the plot (a 0.87 m
                # edge on SE_59N_15E).
                off = apron[rr, cc] & (under[rr, cc] | (dist > flat_half))
                strength[off] = 0.0
                level &= ~off
            if owner is not None:
                # The road's own ditch already holds its way back to the
                # natural ground; another road's bed fills it.
                own = (owner[rr, cc] == piece_at[station]) & (dist > flat_half)
                strength[own] = 0.0
            ground = work[rr, cc]
            # A loose end claims nothing (``_loose_ends``), so it lays nothing
            # over another road's claim either: that cell got this road's
            # height and kept the other's claim on it, and the street's bed,
            # which would have mended it, then kept off.
            share = _share(
                np.maximum(outside - _GREATER_CLAIM_M, 0.0) + ROAD_BED_MARGIN_M * loose_here[station],
                claims[rr, cc] * _CLAIM_STEP_M,
            )
            laid = ground + (bed.astype(np.float32) - ground) * (strength * share)
            if fording:
                # #668: a ford never raises the stream's carve, it cuts it.
                laid = np.where(own_ford & (protect_mask[rr, cc] > 0), np.minimum(laid, ground), laid)
            work[rr, cc] = laid
            touched[rr, cc] |= strength > 0
            flat[rr[level], cc[level]] = True
            claims[rr[level], cc[level]] = np.minimum(
                claims[rr[level], cc[level]],
                np.minimum(np.rint(
                    (outside[level] + ROAD_BED_MARGIN_M * loose_here[station[level]]) / _CLAIM_STEP_M
                ), _NO_CLAIM - 1).astype(np.uint8),
            )
            streets = level & is_street[station]
            street_flat[rr[streets], cc[streets]] = True
        del cells_by_band, tree

    if rail_cells is not None:
        touched |= rail_cells["touched"]
    if not touched.any():
        return elevation, None

    # Only the cells the bed reaches are written, in the raster's own type:
    # everything else comes back bit for bit.
    result = elevation.copy()
    result[touched] = work[touched].astype(elevation.dtype)
    change = work[touched] - elevation[touched].astype(np.float32)
    moved = np.abs(change)
    del work
    if bridges and bridge_stats is not None:
        # #375: no ground stands up through a deck. After every bed, so
        # nothing raises it again; the roads' and railways' own beds and the
        # buildings' plots beside a deck are left as they are.
        from services.road_bridges import cut_under_decks, mark_ends_on_water

        beds = flat | core | (rail_cells["flat"] if rail_cells is not None else False)
        if apron is not None:
            beds = beds | apron
        bridge_stats.update(cut_under_decks(
            result, bridges, beds, size, natural=elevation,
            geometry=relay.decks if relay is not None else None,
        ))
        mark_ends_on_water(bridges, protect_mask, size)

    # How far the road itself was moved, as opposed to the ground beside it:
    # on a road that follows the terrain this stays small whatever the slope.
    roads = [p for p in pieces if not p.rail]
    centre = (
        np.abs(np.concatenate([(p.profile - p.natural)[p.valid & (p.weight >= 1.0)] for p in roads]))
        if roads else np.zeros(0)
    )
    stats = {
        "roads": len(roads),
        # Both come from the network as it arrives. A town with no junction
        # and no bridge means the roads no longer share their points, or lost
        # their tags, on the way here.
        "junctions_joined": junctions,
        "structures_skipped": counts.get("structures", 0),
        **({"bridges": bridge_stats} if bridge_stats is not None else {}),
        **({"fords": ford_stats} if ford_stats is not None else {}),
        **({"quays": counts["quays"]} if "quays" in counts else {}),
        "cells_levelled": int(flat.sum()),
        "cells_changed": int((moved > 0.005).sum()),
        "share_of_terrain": float(touched.mean()),
        "max_cut_m": float(max(0.0, -change.min())),
        "max_fill_m": float(max(0.0, change.max())),
        "p95_change_m": float(np.percentile(moved, 95)) if moved.size else 0.0,
        "centreline_max_change_m": float(centre.max()) if centre.size else 0.0,
        "centreline_p99_change_m": float(np.percentile(centre, 99)) if centre.size else 0.0,
        "ditch_roads": ditch_roads,
        # #637: stretches of ditch road with a path beside them, and their
        # length: no ditch is cut on the path's side there.
        "path_strips": len(path_strips),
        "path_strip_m": round(sum(s.length_m for s in path_strips), 1),
        "ditch_cells": 0,
        "flat": flat,
        "street_flat": street_flat,
        "ditch": None,
        "entrances": [],
        "field_ditch_cells": 0,
        "field_ditch": None,
    }
    if rail_cells is not None:
        stats["rail"] = _rail_stats(
            [p for p in pieces if p.rail], roads, rail_cells, elevation, result,
        )
    if field_cut is not None:
        # #488: as the road ditches, less what a bed was laid over.
        field = field_cut & ~flat
        if rail_cells is not None:
            field &= ~rail_cells["touched"]
        stats["field_ditch_cells"] = int(field.sum())
        stats["field_ditch"] = field
    if cut is not None:
        # A ditch a crossing road's bed was laid over is no ditch any more.
        ditch = cut & ~flat
        if rail_cells is not None:
            # Nor is one a railway's bed or slope was laid over.
            ditch &= ~rail_cells["touched"]
        stats["ditch_cells"] = int(ditch.sum())
        # What the forests keep off: the ditch and the entrances across it.
        stats["ditch"] = ditch | (crossing & ~flat)
        # Where a culvert may go (#334); the caller decides on the finished
        # ground.
        if relay is not None and relay.entrances is not None:
            stats["entrances"] = [dict(entrance) for entrance in relay.entrances]
        else:
            stats["entrances"] = [
                entrance for piece in pieces if piece.ditch for entrance in _entrances(piece)
            ] + _way_crossings(pieces)
            if relay is not None:
                # The caller's list is its own: a later lay hands out copies.
                relay.entrances = [dict(entrance) for entrance in stats["entrances"]]
    return result, stats
