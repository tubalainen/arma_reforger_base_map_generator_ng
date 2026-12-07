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
carved them, and a bed across a stream would be a dam), ways tagged as a
bridge or a tunnel (a bed there would be an embankment across the valley or a
trench through the hill), and the ground of a building that the bed would
undermine or whose plot has to be levelled (``build_road_bed``'s
``building_masks``). A road therefore still dips into a carved stream it
crosses. Bridges are their own piece of work.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from scipy.spatial import cKDTree

from config.roads import (
    ROAD_BED_JUNCTION_BLEND_M,
    ROAD_BED_MARGIN_M,
    ROAD_BED_PROFILE_SIGMA_M,
    ROAD_CLASS_RANK,
    ROAD_BED_SHOULDER_M,
    ROAD_BED_WATER_FEATHER_M,
    ROAD_STREET_CLASSES,
    ROAD_SURFACE_PROP,
)
from services.road_topology import road_rank
from services.utils.rasterize import _clip_polyline
from services.utils.terrain_surface import sample_surface_local

logger = logging.getLogger(__name__)

# A stretch of road with less than this share of its smoothing kernel on dry
# ground inside the terrain has no height of its own (the middle of a causeway).
_MIN_SUPPORT = 0.05
_LEAST_IMPORTANT_RANK = max(ROAD_CLASS_RANK.values())
# Rows of the raster handled at a time when the ground is given its height.
_BAND_ROWS = 1024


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


class _Piece:
    """One road of the network, as stations along its centre line."""

    __slots__ = (
        "feature", "level", "width", "street", "s", "x", "z", "natural",
        "weight", "profile", "valid", "vertex_s",
    )


def _smooth_along(height: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """``height`` smoothed along the road with a Gaussian of ``sigma``
    samples, counting only samples with ``weight``. Returns the smoothed
    heights and the share of the kernel that had weight.

    The ends are extended by point reflection, so a road that climbs steadily
    keeps its grade right up to its end, and ends exactly on the ground it
    starts from. Every road that ends at a junction therefore ends at the
    same height there.
    """
    n = len(height)
    pad = min(n - 1, int(math.ceil(4.0 * sigma)))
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


def _pieces(road_features, transformer, elevation, keep, cell_size_m, counts=None) -> list[_Piece]:
    """The roads that get a bed, sampled every half cell along their centre
    lines, each with the natural ground under it. ``counts["structures"]``
    is raised for every bridge or tunnel left out."""
    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return []
    width_m, depth_m = size
    rows, cols = elevation.shape
    step = cell_size_m / 2.0
    reach = ROAD_BED_PROFILE_SIGMA_M * 4.0
    pieces: list[_Piece] = []
    for feature in (road_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        if geom.get("type") != "LineString":
            continue
        if _is_structure(props):
            if counts is not None:
                counts["structures"] = counts.get("structures", 0) + 1
            continue
        built = _built_width_m(feature)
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
        piece.level = _level(feature)
        piece.width = float(built)
        piece.street = props.get("highway") in ROAD_STREET_CLASSES
        piece.vertex_s = vertex_s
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
        if not piece.weight.any():
            continue
        piece.profile, support = _smooth_along(
            piece.natural, piece.weight, max(ROAD_BED_PROFILE_SIGMA_M / step, 0.5),
        )
        piece.valid = inside & (support >= _MIN_SUPPORT)
        if piece.valid.any():
            pieces.append(piece)
    return pieces


def _join_at_junctions(pieces: list[_Piece]) -> int:
    """Give the roads that meet at a point of the network one height there.

    The most important road through the junction keeps its own; roads of one
    class meet in the middle. Every other road is moved onto that height and
    eased back to its own over ``ROAD_BED_JUNCTION_BLEND_M``. Returns the
    number of junctions: points of the network that two or more roads share.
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
    blend = ROAD_BED_JUNCTION_BLEND_M
    # Twice: the height a road gives a junction can itself have been moved by
    # the junction next to it.
    for _ in range(2):
        anchors: dict[int, dict[float, list[float]]] = {}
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
        for index, at_delta in anchors.items():
            piece = pieces[index]
            length = float(piece.s[-1])
            ats = sorted(at_delta)
            deltas = [float(np.mean(at_delta[at])) for at in ats]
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
            piece.profile = piece.profile + np.interp(piece.s, xs, ys)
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


def build_road_bed(
    elevation: np.ndarray,
    road_features: Optional[dict],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
    building_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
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
            them and fades in after that.
        building_masks: ``building_pads.building_ground_masks``: the ground
            under the buildings, and that plus their aprons. A building keeps
            the ground it stands on. A driveway, a track or a path keeps off
            the apron too: it belongs to the plot and is levelled with it. A
            street is level across its whole bed up to the building itself,
            and only its shoulder stops at the apron: the plot is then
            levelled from natural ground, and meets the street in a bank.

    Returns ``(elevation, stats)``. ``stats`` is ``None`` when there was
    nothing to do, and then ``elevation`` is the array that was passed in.
    ``stats["flat"]`` and ``stats["street_flat"]`` are boolean rasters of the
    cells that now carry a road's height (all roads / streets only); the
    caller pops them before the stats go anywhere.
    """
    shape = elevation.shape
    rows, cols = shape
    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return elevation, None
    width_m, depth_m = size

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

    under = apron = None
    if building_masks is not None:
        under, apron = building_masks
        if under.shape != shape or apron.shape != shape or not apron.any():
            under = apron = None

    # --- 1. each road's height along itself ------------------------------
    counts: dict[str, int] = {}
    pieces = _pieces(road_features, transformer, elevation, keep, cell_size_m, counts)
    if not pieces:
        return elevation, None
    junctions = _join_at_junctions(pieces)

    # --- 2 and 3. the ground beside it ------------------------------------
    # One class and built width at a time, the least important first, so the
    # more important road is laid over the lesser one where they overlap.
    margin, shoulder = ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M
    work = elevation.astype(np.float32)
    flat = np.zeros(shape, dtype=bool)
    street_flat = np.zeros(shape, dtype=bool)
    touched = np.zeros(shape, dtype=bool)
    lines_of = {
        id(feature): runs
        for feature, runs in road_pixel_lines(
            {"features": [piece.feature for piece in pieces]}, transformer, shape,
        )
    }
    tiers: dict[tuple[int, bool, float], list[_Piece]] = {}
    for piece in pieces:
        tiers.setdefault((piece.level, piece.street, piece.width), []).append(piece)
    for (_, _, built), members in sorted(tiers.items()):
        flat_half = built / 2.0 + margin
        streets_here = members[0].street
        lines = [(m.feature, lines_of[id(m.feature)]) for m in members if id(m.feature) in lines_of]
        if not lines:
            continue
        # A little wider than the bed can reach; the distance below decides.
        draw_px = 2 * (half_width_px(built, cell_size_m, margin + shoulder) + 1) + 1
        near = _draw(shape, lines, lambda f, w=draw_px: w)
        if keep is not None:
            near &= keep > 0
        if not near.any():
            continue
        valid = [m.valid for m in members]
        sx = np.concatenate([m.x[v] for m, v in zip(members, valid)])
        sz = np.concatenate([m.z[v] for m, v in zip(members, valid)])
        tree = cKDTree(np.column_stack([sx, sz]))
        heights = np.concatenate([m.profile[v] for m, v in zip(members, valid)])
        is_street = np.concatenate([
            np.full(int(v.sum()), m.street, dtype=bool) for m, v in zip(members, valid)
        ])
        # Whether the station after this one is the next one along the same
        # road: the stretch between them is then a piece of centre line.
        joined = np.concatenate([
            np.append(np.diff(np.flatnonzero(v)) == 1, False) for v in valid
        ])
        for top in range(0, rows, _BAND_ROWS):
            band = slice(top, min(top + _BAND_ROWS, rows))
            rr, cc = np.nonzero(near[band])
            if not rr.size:
                continue
            rr += top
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
            rr, cc, station = rr[hit], cc[hit], station[hit]
            dist, bed = _project(points[hit], station, sx, sz, heights, joined)
            strength = np.clip(
                (flat_half + shoulder - dist) / shoulder, 0.0, 1.0,
            ).astype(np.float32)
            level = strength >= 1.0
            if keep is not None:
                held = keep[rr, cc]
                strength *= held
                level &= held >= 1.0
            if apron is not None:
                off = apron[rr, cc]
                if streets_here:
                    off &= under[rr, cc] | (dist > flat_half)
                strength[off] = 0.0
                level &= ~off
            ground = work[rr, cc]
            work[rr, cc] = ground + (bed.astype(np.float32) - ground) * strength
            touched[rr, cc] |= strength > 0
            flat[rr[level], cc[level]] = True
            streets = level & is_street[station]
            street_flat[rr[streets], cc[streets]] = True
        del near, tree

    if not touched.any():
        return elevation, None

    # Only the cells the bed reaches are written, in the raster's own type:
    # everything else comes back bit for bit.
    result = elevation.copy()
    result[touched] = work[touched].astype(elevation.dtype)
    change = work[touched] - elevation[touched].astype(np.float32)
    moved = np.abs(change)
    del work

    # How far the road itself was moved, as opposed to the ground beside it:
    # on a road that follows the terrain this stays small whatever the slope.
    centre = np.abs(np.concatenate([(p.profile - p.natural)[p.valid & (p.weight >= 1.0)] for p in pieces]))
    stats = {
        "roads": len(pieces),
        # Both come from the network as it arrives. A town with no junction
        # and no bridge means the roads no longer share their points, or lost
        # their tags, on the way here.
        "junctions_joined": junctions,
        "structures_skipped": counts.get("structures", 0),
        "cells_levelled": int(flat.sum()),
        "cells_changed": int((moved > 0.005).sum()),
        "share_of_terrain": float(touched.mean()),
        "max_cut_m": float(max(0.0, -change.min())),
        "max_fill_m": float(max(0.0, change.max())),
        "p95_change_m": float(np.percentile(moved, 95)) if moved.size else 0.0,
        "centreline_max_change_m": float(centre.max()) if centre.size else 0.0,
        "centreline_p99_change_m": float(np.percentile(centre, 99)) if centre.size else 0.0,
        "flat": flat,
        "street_flat": street_flat,
    }
    return result, stats
