"""
Shrub lines along roads, ponds and railways, and shrubs at the foot of
power-line poles (#480).

Pure geometry and numpy, like ``forest_planter``: no file IO, no network, no
clock. The project generator hands over the edges (centre lines with the
distance from the line to the edge, rings with their outside), the ground the
shrubs must keep off and a seed; it gets back where each shrub stands. The
same inputs always give the same shrubs.

How a line is planted: for each side of each edge, the profile says how many
shrubs stand at each distance outside it (``config.shrub_lines``). Candidates
are drawn at random stations along the edge and at distances drawn from the
profile, several times as many as wanted; a smooth random field then leaves
part of the line empty and keeps the rest in proportion, so the count is the
profile's and the shrubs stand in clumps with gaps between them. Then
whatever stands on ground that must stay clear is dropped:

* the clear ground of the map (roads and their shoulder, water, buildings,
  railways, decks, aprons), as shapes;
* closed land (forests, towns, gardens, yards, crops): no line there;
* ground known only as a raster (ditch bottoms, water beds): the planter's
  ``GroundMask``;
* a candidate nearer to another edge than to its own: that ground is the
  other edge's, and two roads side by side get one line, not two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.forest_trees import TREE_MIN_SPACING_M, TreeKind
from config.shrub_lines import EdgeProfile
from services.forest_planter import (
    _EMPTY,
    GroundMask,
    PlantedForest,
    TerrainHeights,
    _stand,
    patch_field,
)

# Candidates drawn per shrub wanted, before the clumps are cut out of them.
_OVERSAMPLE = 6
# Densified edge points for the nearest-edge test, this far apart.
_EDGE_STEP_M = 1.0


@dataclass
class Edge:
    """One edge a line grows along.

    ``coords`` is a polyline (an (n, 2) array of terrain-local x, z). ``start_m``
    is the distance from it to the edge proper (half a road's width; 0 for a
    shore). ``sides`` lists the sides that get a line: +1 is the left of the
    direction of travel, -1 the right. ``key`` names it (seeds, the
    nearest-edge test)."""
    coords: np.ndarray
    start_m: float = 0.0
    sides: tuple[int, ...] = (1, -1)
    key: str = ""
    length_m: float = field(init=False)

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=np.float64).reshape(-1, 2)
        seg = np.diff(self.coords, axis=0)
        self.length_m = float(np.hypot(seg[:, 0], seg[:, 1]).sum()) if len(seg) else 0.0


def _stations(coords: np.ndarray, along: np.ndarray):
    """Points and unit left normals at distances ``along`` the polyline."""
    seg = np.diff(coords, axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    i = np.clip(np.searchsorted(cum, along, side="right") - 1, 0, len(seg) - 1)
    # A zero-length segment has no direction: take the next one that has.
    ln_safe = np.where(ln > 0, ln, 1.0)
    u = seg / ln_safe[:, None]
    t = (along - cum[i])[:, None]
    p = coords[i] + u[i] * t
    n = np.column_stack([-u[i, 1], u[i, 0]])
    return p, n


def _draw_offsets(profile: EdgeProfile, n: int, rng) -> np.ndarray:
    """Distances from the edge drawn from the profile (piecewise uniform)."""
    bands = np.array(profile.bands, dtype=np.float64)
    w = (bands[:, 1] - bands[:, 0]) * bands[:, 2]
    if n <= 0 or w.sum() <= 0:
        return np.zeros(0)
    b = rng.choice(len(bands), size=n, p=w / w.sum())
    return rng.uniform(bands[b, 0], bands[b, 1])


def ditch_shift(mask: Optional[GroundMask], px, pz, nx, nz, start, search_m: float,
                exact: bool = False) -> np.ndarray:
    """How far past the carriageway edge the ditch beside it reaches, at each
    station and side (0 where there is none): probe outwards along the normal
    every metre up to ``search_m``; the shift is one metre past the last
    probe on the ditch. ``exact`` reads the ditch itself (``GroundMask.on``)
    rather than with the cell of margin ``touches`` adds (#487)."""
    px = np.asarray(px, dtype=np.float64)
    if mask is None or not px.size or search_m <= 0:
        return np.zeros(px.size)
    shift = np.zeros(px.size)
    for d in np.arange(1.0, search_m + 0.5, 1.0):
        q = (px + nx * (start + d), pz + nz * (start + d))
        on = mask.on(*q) if exact else mask.touches(*q)
        shift = np.where(on, d + 1.0, shift)
    return shift


def ditch_step(mask: Optional[GroundMask], px, pz, nx, nz, start, probe_m: float,
               width_m: float) -> np.ndarray:
    """``width_m`` at each station whose ditch bottom (``probe_m`` past
    ``start``) is on the mask, 0 elsewhere: a ditch of known width, where the
    probe outwards of ``ditch_shift`` would overshoot a narrow strip."""
    px = np.asarray(px, dtype=np.float64)
    if mask is None or not px.size:
        return np.zeros(px.size)
    on = mask.touches(px + nx * (start + probe_m), pz + nz * (start + probe_m))
    return np.where(on, float(width_m), 0.0)


def _clear_of_shapes(x, z, shapes, tree=None) -> np.ndarray:
    """True where ``(x, z)`` is outside every geometry of ``shapes``."""
    import shapely

    keep = np.ones(np.asarray(x).size, dtype=bool)
    if not shapes or not keep.size:
        return keep
    if tree is None:
        tree = shapely.STRtree(shapes)
    # #755: the tree finds each point's candidate shapes by their boxes; the
    # test itself runs on the prepared shape. A predicate query prepares the
    # point instead, and a point in a big forest or field outline then walks
    # its whole ring (about 11x slower on a 20 km map). Same answer.
    geoms = tree.geometries
    shapely.prepare(geoms)
    points = shapely.points(x, z)
    at, shape = tree.query(points)
    if at.size:
        inside = shapely.intersects(geoms[shape], points[at])
        keep[np.unique(at[inside])] = False
    return keep


def _slope_deg(heights: Optional[TerrainHeights], x, z, step: float = 1.0) -> np.ndarray:
    if heights is None:
        return np.zeros(np.asarray(x).size)
    gx = (heights.at(x + step, z) - heights.at(x - step, z)) / (2 * step)
    gz = (heights.at(x, z + step) - heights.at(x, z - step)) / (2 * step)
    s = np.degrees(np.arctan(np.hypot(gx, gz)))
    return np.where(np.isfinite(s), s, 90.0)


def _thin(x, z, min_m: float):
    """Drop one of every pair of points closer than ``min_m``."""
    if x.size < 2 or min_m <= 0:
        return np.ones(x.size, dtype=bool)
    from scipy.spatial import cKDTree

    pairs = cKDTree(np.column_stack([x, z])).query_pairs(min_m, output_type="ndarray")
    ok = np.ones(x.size, dtype=bool)
    if pairs.size:
        ok[np.max(pairs, axis=1)] = False
    return ok


@dataclass
class Ground:
    """What the shrubs keep off. ``clear`` and ``closed`` are lists of shapely
    geometries (with their STRtrees, if the caller has them); ``keep_off`` is
    raster ground; ``terrain`` the plantable rectangle (x0, z0, x1, z1)."""
    clear: Sequence = ()
    clear_tree: object = None
    closed: Sequence = ()
    closed_tree: object = None
    keep_off: Optional[GroundMask] = None
    terrain: Optional[tuple[float, float, float, float]] = None

    def allows(self, x, z) -> np.ndarray:
        keep = np.ones(np.asarray(x).size, dtype=bool)
        if not keep.size:
            return keep
        if self.terrain is not None:
            x0, z0, x1, z1 = self.terrain
            keep &= (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)
        if self.keep_off is not None:
            keep &= ~self.keep_off.touches(x, z)
        idx = np.flatnonzero(keep)
        if idx.size and self.clear:
            keep[idx[~_clear_of_shapes(x[idx], z[idx], self.clear, self.clear_tree)]] = False
        idx = np.flatnonzero(keep)
        if idx.size and self.closed:
            keep[idx[~_clear_of_shapes(x[idx], z[idx], self.closed, self.closed_tree)]] = False
        return keep


def plant_lines(
    edges: Sequence[Edge],
    profile: EdgeProfile,
    species: Sequence[TreeKind],
    heights: Optional[TerrainHeights],
    seed: int,
    ground: Optional[Ground] = None,
    *,
    ditches: Optional[GroundMask] = None,
    ditch_search_m: float = 0.0,
    ditch_exact: bool = False,
    ditch_fixed: Optional[tuple[float, float]] = None,
    max_slope_deg: Optional[float] = None,
    others: Sequence[Edge] = (),
) -> PlantedForest:
    """Plant the shrub line on each side of each edge (see the module doc).

    ``others`` are edges that get their own line elsewhere but whose ground
    is theirs all the same (the trails beside a road).

    With ``ditches``, a side whose carriageway edge has a ditch beyond it is
    measured from the ditch's outer side instead (#332 roads); with
    ``ditch_fixed`` (probe, width) the ditch's width is known and only its
    presence is read, at its bottom."""
    edges = [e for e in edges if e.length_m > 0 and len(e.coords) >= 2 and e.sides]
    if not edges or not species or profile.per_100m <= 0:
        return _EMPTY
    rng = np.random.default_rng(seed)
    xs, zs, own, offs = [], [], [], []
    for k, e in enumerate(edges):
        for side in e.sides:
            wanted = profile.per_100m * e.length_m / 100.0
            n = int(rng.poisson(wanted * _OVERSAMPLE))
            if n <= 0:
                continue
            along = rng.uniform(0.0, e.length_m, n)
            p, nrm = _stations(e.coords, along)
            nrm = nrm * side
            o = _draw_offsets(profile, n, rng)
            if ditch_fixed is not None:
                shift = ditch_step(ditches, p[:, 0], p[:, 1], nrm[:, 0], nrm[:, 1],
                                   e.start_m, *ditch_fixed)
            else:
                shift = ditch_shift(ditches, p[:, 0], p[:, 1], nrm[:, 0], nrm[:, 1],
                                    e.start_m, ditch_search_m, exact=ditch_exact)
            r = e.start_m + shift + o
            xs.append(p[:, 0] + nrm[:, 0] * r)
            zs.append(p[:, 1] + nrm[:, 1] * r)
            own.append(np.full(n, k))
            offs.append(o)
    if not xs:
        return _EMPTY
    x, z = np.concatenate(xs), np.concatenate(zs)
    own, offs = np.concatenate(own), np.concatenate(offs)

    # Clumps and gaps: the field keeps (1 - gap_share) of the ground and the
    # chance is scaled so the count stays the profile's.
    f = patch_field(x, z, profile.grain_m, seed)
    w = np.ones(x.size)
    if 0.0 < profile.gap_share < 1.0:
        floor = float(np.quantile(f, profile.gap_share))
        w = np.clip((f - floor) / max(1.0 - floor, 1e-9), 0.0, 1.0)
    mean_w = float(w.mean())
    if mean_w <= 0:
        return _EMPTY
    keep = rng.uniform(0.0, 1.0, x.size) < np.minimum(w / (mean_w * _OVERSAMPLE), 1.0)
    x, z, own, offs = x[keep], z[keep], own[keep], offs[keep]

    # Nearer to another edge than to its own: that ground is the other's.
    mine_ids = {id(e) for e in edges}
    rivals = edges + [o for o in others if id(o) not in mine_ids]
    if len(rivals) > 1 and x.size:
        from scipy.spatial import cKDTree

        pts, ids, starts = [], [], []
        for k, e in enumerate(rivals):
            if e.length_m <= 0 or len(e.coords) < 2:
                continue
            seg_n = max(int(math.ceil(e.length_m / _EDGE_STEP_M)), 1)
            q, _ = _stations(e.coords, np.linspace(0.0, e.length_m, seg_n + 1))
            pts.append(q)
            ids.append(np.full(len(q), k))
            starts.append(np.full(len(q), e.start_m))
        pts, ids, starts = np.concatenate(pts), np.concatenate(ids), np.concatenate(starts)
        d, i = cKDTree(pts).query(np.column_stack([x, z]), k=8)
        i = np.where(np.isfinite(d), i, 0)
        other = np.where((ids[i] != own[:, None]) & np.isfinite(d), d - starts[i], np.inf).min(axis=1)
        mine = np.where((ids[i] == own[:, None]) & np.isfinite(d), d - starts[i], np.inf).min(axis=1)
        ok = other >= mine - _EDGE_STEP_M
        x, z = x[ok], z[ok]

    if ground is not None and x.size:
        ok = ground.allows(x, z)
        x, z = x[ok], z[ok]
    if max_slope_deg is not None and x.size:
        ok = _slope_deg(heights, x, z) <= max_slope_deg
        x, z = x[ok], z[ok]
    ok = _thin(x, z, TREE_MIN_SPACING_M)
    return _stand(x[ok], z[ok], tuple(species), heights, rng)


def plant_round_points(
    points,
    per_point: float,
    radius_m: tuple[float, float],
    species: Sequence[TreeKind],
    heights: Optional[TerrainHeights],
    seed: int,
    ground: Optional[Ground] = None,
) -> PlantedForest:
    """A few shrubs round each point (a pole's foot): a Poisson number with
    mean ``per_point`` each, spread evenly over the ring between the radii."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(pts) or per_point <= 0 or not species:
        return _EMPTY
    rng = np.random.default_rng(seed)
    n = rng.poisson(per_point, len(pts))
    if not n.sum():
        return _EMPTY
    at = np.repeat(pts, n, axis=0)
    r0, r1 = radius_m
    r = np.sqrt(rng.uniform(r0 * r0, r1 * r1, len(at)))
    a = rng.uniform(0.0, 2.0 * math.pi, len(at))
    x = at[:, 0] + r * np.cos(a)
    z = at[:, 1] + r * np.sin(a)
    if ground is not None:
        ok = ground.allows(x, z)
        x, z = x[ok], z[ok]
    ok = _thin(x, z, TREE_MIN_SPACING_M)
    return _stand(x[ok], z[ok], tuple(species), heights, rng)


def outside_sides(ring) -> tuple[int, ...]:
    """The side of a closed ring that faces out: -1 (the right) for a
    counter-clockwise ring, +1 for a clockwise one."""
    import shapely
    from shapely.geometry import LinearRing

    return (-1,) if shapely.is_ccw(LinearRing(ring)) else (1,)
