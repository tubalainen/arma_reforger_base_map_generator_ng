"""
What grows in a power-line corridor through forest (#636).

Pure placement: the lines, the forest outlines, the poles and the ground to
keep off go in; bushes, young trees, grass tufts and stumps come out, as one
``PlantedForest`` whose kinds index ``config.power_corridors.CORRIDOR_SPECIES``.
The project generator writes them as single top-level trees.

Rules (config.power_corridors):

* only inside the forest outlines given (the dressing stops at the outline);
* zones by the distance from the line as a share of its half-width; where
  corridors overlap, a point belongs to the line it is nearest by that share,
  so a neighbour's edge zone never reaches under another line's wires;
* young trees of stage 0 under the wires, 0 and 1 in the middle, 1 at the
  edge; never a later stage;
* nothing taller than the wires' ground clearance less a margin, unless its
  crown stays clear of the outermost wire sideways;
* nothing within a pole's footprint and its margin; no tree near a pole;
* clumps and glades (a smooth random field), seeded per line.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from config.forest_trees import TREE_MIN_SPACING_M, TREE_MAX_TILT_DEG
from config.power_corridors import (
    CORRIDOR_GAP_SHARE, CORRIDOR_KINDS, CORRIDOR_MAX_STAGE, CORRIDOR_MIX, CORRIDOR_PATCH_M,
    CORRIDOR_SEED, CORRIDOR_STUMP_KINDS, CORRIDOR_STUMP_SPECIES, CORRIDOR_STUMPS_PER_HA,
    CORRIDOR_TUFT_GAP_SHARE, CORRIDOR_TUFT_PATCH_M, CORRIDOR_TUFTS_PER_HA, CORRIDOR_ZONES,
    POLE_BUSH_ONLY_M, STAGE0_ONLY_FAMILIES, STAGE0_ONLY_YOUNG_PER_HA, WIRE_CLEARANCE_MARGIN_M,
    WIRE_SIDE_MARGIN_M, CorridorZone,
)
from services.forest_planter import _EMPTY, PlantedForest, TerrainHeights, forest_seed, patch_field

logger = logging.getLogger(__name__)

# A line is planted in pieces of at most this length: each piece's own box
# is filled with candidates, so a long diagonal line costs no more than its
# corridor's area.
CHUNK_M = 100.0

GROUPS = ("bush", "young", "tuft", "stump")
_BUSH, _YOUNG, _TUFT, _STUMP = range(4)
_POOL_MAIN, _POOL_TUFT, _POOL_STUMP = range(3)

_KIND_INDEX = {k.kind.guid: i for i, k in enumerate(CORRIDOR_KINDS)}
_STUMP_INDEX = {k.guid: len(CORRIDOR_KINDS) + i for i, k in enumerate(CORRIDOR_STUMP_KINDS)}
_TOP = np.array([k.top_m for k in CORRIDOR_KINDS] + [0.0] * len(CORRIDOR_STUMP_KINDS))
_HALF = np.array([k.half_m for k in CORRIDOR_KINDS] + [0.0] * len(CORRIDOR_STUMP_KINDS))
_SCALE_MIN = np.array([k.kind.scale_min for k in CORRIDOR_KINDS]
                      + [k.scale_min for k in CORRIDOR_STUMP_KINDS])
_SCALE_MAX = np.array([k.kind.scale_max for k in CORRIDOR_KINDS]
                      + [k.scale_max for k in CORRIDOR_STUMP_KINDS])


@dataclass(frozen=True)
class CorridorLine:
    """One line's corridor: its centre line (a shapely LineString, terrain
    metres), the cut's half-width, the family's key, the wires' ground
    clearance and how far the outermost wire hangs from the centre line."""

    line: object
    half_m: float
    family: str
    clearance_m: float
    wire_reach_m: float

    @property
    def key(self) -> str:
        """Where the line runs, to the metre: its seed's name. The same line
        gets the same plants whatever else is on the map."""
        (x0, z0), (x1, z1) = self.line.coords[0], self.line.coords[-1]
        return f"{self.family}|{x0:.0f},{z0:.0f}|{x1:.0f},{z1:.0f}|{self.line.length:.0f}"


def zone_densities(zone: CorridorZone, family: str) -> tuple[float, float]:
    """``(bushes, young trees)`` per hectare in ``zone`` for a family."""
    if family in STAGE0_ONLY_FAMILIES:
        return zone.bushes_per_ha, STAGE0_ONLY_YOUNG_PER_HA
    return zone.bushes_per_ha, zone.young_per_ha


def zone_stages(zone: CorridorZone, family: str) -> tuple[tuple[int, float], ...]:
    """The growth stages of ``zone``'s young trees and each one's share."""
    if family in STAGE0_ONLY_FAMILIES:
        return ((0, 1.0),)
    return tuple((s, w) for s, w in zone.stages if s <= CORRIDOR_MAX_STAGE)


def zone_of(share: np.ndarray) -> np.ndarray:
    """The index into CORRIDOR_ZONES of each distance share (0 = on the
    line, 1 = at the cut's side)."""
    edges = np.array([z.hi for z in CORRIDOR_ZONES[:-1]])
    return np.searchsorted(edges, share, side="right")


def clear_of_wires(top_m, half_m, dist_m, clearance_m, wire_reach_m) -> np.ndarray:
    """Whether an object ``top_m`` high and ``half_m`` wide, ``dist_m`` from
    the line's centre, keeps clear of the wires: under them by the margin,
    or beside the outermost one by the side margin."""
    low = np.asarray(top_m) <= np.asarray(clearance_m) - WIRE_CLEARANCE_MARGIN_M
    aside = np.asarray(dist_m) - np.asarray(half_m) >= np.asarray(wire_reach_m) + WIRE_SIDE_MARGIN_M
    return low | aside


@lru_cache(maxsize=None)
def _field_level(share: float) -> float:
    """The level ``patch_field`` is below on ``share`` of the ground. The
    field is a blend of uniform numbers, not uniform itself; its
    distribution is the same for every seed and grain, so the level is
    read once off a fixed sample. A constant: a line's glades do not move
    when another line is added to the map."""
    side = np.arange(0.0, 400.0, 0.37)
    gx, gz = np.meshgrid(side, side)
    return float(np.quantile(patch_field(gx.ravel(), gz.ravel(), 1.0, 12345), share))


def _chunks(line, step: float = CHUNK_M) -> list:
    from shapely.ops import substring

    length = float(line.length)
    n = max(1, int(np.ceil(length / step)))
    return [substring(line, length * i / n, length * (i + 1) / n) for i in range(n)]


def _max_main_density(family: str) -> float:
    return max(sum(zone_densities(z, family)) for z in CORRIDOR_ZONES)


def _pick(mix, u: np.ndarray) -> np.ndarray:
    """A species index for each uniform number ``u`` (0..1), by weight."""
    weights = np.array([w for _, w in mix], dtype=np.float64)
    index = np.array([_KIND_INDEX[k.kind.guid] for k, _ in mix])
    edges = np.cumsum(weights) / weights.sum()
    return index[np.minimum(np.searchsorted(edges, u, side="right"), len(mix) - 1)]


def _pick_stump(species, u: np.ndarray) -> np.ndarray:
    weights = np.array([k.weight for k in species], dtype=np.float64)
    index = np.array([_STUMP_INDEX[k.guid] for k in species])
    edges = np.cumsum(weights) / weights.sum()
    return index[np.minimum(np.searchsorted(edges, u, side="right"), len(species) - 1)]


def plant_corridors(
    lines: Sequence[CorridorLine],
    forests: Sequence[tuple[object, str]],
    poles: Sequence[tuple[float, float, object]],
    heights: Optional[TerrainHeights],
    salt: str = "",
    ground=None,
) -> tuple[PlantedForest, dict]:
    """Plant every corridor where it crosses a forest.

    ``forests``: ``(polygon, generator)`` of each forest outline, uncut
    (terrain metres); only generators in ``CORRIDOR_MIX`` are dressed.
    ``poles``: ``(x, z, keep_out)`` per pole, ``keep_out`` its footprint
    grown by the pole margin. ``ground``: a ``shrub_lines.Ground`` of what
    else to keep off (roads, water, buildings), or None. ``salt``: the
    map's name, mixed into every seed.

    Returns the objects and the numbers: per zone the hectares of corridor
    in forest and what was planted there, by group.
    """
    import shapely
    from shapely import STRtree

    stats = _empty_stats()
    lines = [ln for ln in lines if ln.half_m > 0 and ln.line is not None
             and not ln.line.is_empty and ln.line.length > 0]
    woods = [(g, gen) for g, gen in forests
             if gen in CORRIDOR_MIX and g is not None and not g.is_empty]
    if not lines or not woods:
        return _EMPTY, stats
    wood_geoms = [g for g, _ in woods]
    wood_tree = STRtree(wood_geoms)
    wood_gen = np.array([list(CORRIDOR_MIX).index(gen) for _, gen in woods])

    chunk_geoms: list = []
    chunk_line: list[int] = []
    for i, ln in enumerate(lines):
        for piece in _chunks(ln.line):
            chunk_geoms.append(piece)
            chunk_line.append(i)
    chunk_line_arr = np.array(chunk_line)
    half = np.array([ln.half_m for ln in lines])
    max_half = float(half.max())
    chunk_tree = STRtree(chunk_geoms)

    # 1. Candidates: uniform in each piece's own box, every random number an
    # object will need drawn here, from its line's own generator.
    cols = {k: [] for k in ("x", "z", "chunk", "pool", "u")}
    c0 = 0
    for i, ln in enumerate(lines):
        rng = np.random.default_rng(forest_seed(f"{CORRIDOR_SEED}|{ln.key}", salt))
        dens = (
            _max_main_density(ln.family) / (1.0 - CORRIDOR_GAP_SHARE),
            CORRIDOR_TUFTS_PER_HA / (1.0 - CORRIDOR_TUFT_GAP_SHARE),
            CORRIDOR_STUMPS_PER_HA,
        )
        n_chunks = int((chunk_line_arr == i).sum())
        for c in range(c0, c0 + n_chunks):
            x0, z0, x1, z1 = chunk_geoms[c].bounds
            x0, z0, x1, z1 = x0 - ln.half_m, z0 - ln.half_m, x1 + ln.half_m, z1 + ln.half_m
            area_ha = (x1 - x0) * (z1 - z0) / 1e4
            for pool, d in enumerate(dens):
                n = int(rng.poisson(d * area_ha))
                # drawn even when the piece lies in no forest: the next
                # piece's plants must not depend on this one's forest
                cols["x"].append(rng.uniform(x0, x1, n))
                cols["z"].append(rng.uniform(z0, z1, n))
                cols["u"].append(rng.uniform(0.0, 1.0, (n, 8)))
                cols["chunk"].append(np.full(n, c))
                cols["pool"].append(np.full(n, pool))
        c0 += n_chunks
    x = np.concatenate(cols["x"])
    z = np.concatenate(cols["z"])
    u = np.concatenate(cols["u"])
    chunk = np.concatenate(cols["chunk"])
    pool = np.concatenate(cols["pool"])
    if not x.size:
        return _EMPTY, stats

    # 2. Whose point is it: the piece it is nearest, by the share of that
    # piece's half-width. A point drawn from another piece's box is dropped
    # (its own piece draws there too), so the corridor is covered once.
    points = shapely.points(x, z)
    pt, ch = chunk_tree.query(points, predicate="dwithin", distance=max_half)
    share = shapely.distance(points[pt], np.array(chunk_geoms, dtype=object)[ch]) / half[chunk_line_arr[ch]]
    order = np.lexsort((ch, share, pt))
    pt, ch, share = pt[order], ch[order], share[order]
    first = np.ones(pt.size, dtype=bool)
    first[1:] = pt[1:] != pt[:-1]
    best_ch = np.full(x.size, -1)
    best_share = np.full(x.size, np.inf)
    best_ch[pt[first]] = ch[first]
    best_share[pt[first]] = share[first]
    keep = (best_ch == chunk) & (best_share <= 1.0)

    # 3. Only inside a dressed forest's outline.
    idx = np.flatnonzero(keep)
    gen = np.full(x.size, -1)
    if idx.size:
        p, w = wood_tree.query(points[idx], predicate="within")
        # a point in two overlapping outlines takes the first
        o = np.lexsort((w, p))
        p, w = p[o], w[o]
        f = np.ones(p.size, dtype=bool)
        f[1:] = p[1:] != p[:-1]
        gen[idx[p[f]]] = wood_gen[w[f]]
    keep &= gen >= 0

    def sub(mask):
        nonlocal x, z, u, chunk, pool, gen, best_share
        x, z, u, chunk, pool, gen, best_share = (
            a[mask] for a in (x, z, u, chunk, pool, gen, best_share))

    sub(keep)
    line_of = chunk_line_arr[chunk]
    zone = zone_of(best_share)
    family = np.array([ln.family for ln in lines], dtype=object)[line_of] if x.size else np.zeros(0, dtype=object)

    # The corridor's area in forest, per zone, from the even candidates: the
    # main pool's density is known, so its count is the area.
    main = pool == _POOL_MAIN
    for zi, zn in enumerate(CORRIDOR_ZONES):
        ha = 0.0
        for i, ln in enumerate(lines):
            n = int((main & (zone == zi) & (line_of == i)).sum())
            ha += n / (_max_main_density(ln.family) / (1.0 - CORRIDOR_GAP_SHARE))
        stats["zones"][zn.key]["forest_ha"] = round(ha, 3)
    stats["forest_ha"] = round(sum(v["forest_ha"] for v in stats["zones"].values()), 3)
    stats["lines"] = int(np.unique(line_of).size)
    if not x.size:
        return _EMPTY, stats

    # 4. Clumps and glades: the same field over the whole map, so two lines
    # that meet agree. The threshold leaves the gap share of the ground open.
    field_seed = forest_seed(f"{CORRIDOR_SEED}|patches", salt)
    keep = np.ones(x.size, dtype=bool)
    for which, grain, gap, tag in (
        (_POOL_MAIN, CORRIDOR_PATCH_M, CORRIDOR_GAP_SHARE, 0),
        (_POOL_TUFT, CORRIDOR_TUFT_PATCH_M, CORRIDOR_TUFT_GAP_SHARE, 1),
    ):
        sel = np.flatnonzero(pool == which)
        if not sel.size:
            continue
        field = patch_field(x[sel], z[sel], grain, field_seed + tag)
        keep[sel[field < _field_level(gap)]] = False

    # 5. What each point is. Main pool: thinned to its zone's density, then
    # a bush or a young tree by the zone's shares, the tree's stage by the
    # zone's stages.
    group = np.where(pool == _POOL_TUFT, _TUFT, np.where(pool == _POOL_STUMP, _STUMP, _BUSH))
    stage = np.zeros(x.size, dtype=np.int64)
    for fam in set(family.tolist()):
        top_density = _max_main_density(fam)
        for zi, zn in enumerate(CORRIDOR_ZONES):
            sel = np.flatnonzero(main & (zone == zi) & (family == fam))
            if not sel.size:
                continue
            bushes, young = zone_densities(zn, fam)
            keep[sel[u[sel, 0] >= (bushes + young) / top_density]] = False
            is_young = u[sel, 1] >= bushes / (bushes + young) if bushes + young > 0 else np.zeros(sel.size, bool)
            group[sel[is_young]] = _YOUNG
            stages = zone_stages(zn, fam)
            edges = np.cumsum([w for _, w in stages]) / sum(w for _, w in stages)
            pick = np.minimum(np.searchsorted(edges, u[sel, 2], side="right"), len(stages) - 1)
            stage[sel] = np.array([s for s, _ in stages])[pick]

    kind = np.zeros(x.size, dtype=np.int64)
    for gi, generator in enumerate(CORRIDOR_MIX):
        mixes = CORRIDOR_MIX[generator]
        here = gen == gi
        for g, key in ((_BUSH, "bush"), (_TUFT, "tuft")):
            sel = np.flatnonzero(here & (group == g))
            if sel.size:
                kind[sel] = _pick(mixes[key], u[sel, 3])
        for s in range(CORRIDOR_MAX_STAGE + 1):
            sel = np.flatnonzero(here & (group == _YOUNG) & (stage == s))
            if sel.size:
                kind[sel] = _pick(mixes[f"young{s}"], u[sel, 3])
        sel = np.flatnonzero(here & (group == _STUMP))
        if sel.size:
            kind[sel] = _pick_stump(CORRIDOR_STUMP_SPECIES[generator], u[sel, 3])
    scale = _SCALE_MIN[kind] + (_SCALE_MAX[kind] - _SCALE_MIN[kind]) * u[:, 4]

    # 6. Clear of the wires.
    clearance = np.array([ln.clearance_m for ln in lines])[line_of]
    reach = np.array([ln.wire_reach_m for ln in lines])[line_of]
    dist = best_share * half[line_of]
    safe = clear_of_wires(_TOP[kind] * scale, _HALF[kind] * scale, dist, clearance, reach)
    stats["dropped"]["wires"] = int((keep & ~safe).sum())
    keep &= safe

    # 7. The poles: nothing at the foot, no tree near it.
    if poles and keep.any():
        idx = np.flatnonzero(keep)
        pts = shapely.points(x[idx], z[idx])
        foot_tree = STRtree([p[2] for p in poles])
        hit = np.unique(foot_tree.query(pts, predicate="intersects")[0])
        keep[idx[hit]] = False
        stats["dropped"]["pole_foot"] = int(hit.size)
        from scipy.spatial import cKDTree

        near = cKDTree(np.array([(p[0], p[1]) for p in poles])).query(
            np.column_stack([x[idx], z[idx]]), k=1, distance_upper_bound=POLE_BUSH_ONLY_M)[0]
        trees_near = np.isfinite(near) & (group[idx] == _YOUNG)
        keep[idx[trees_near]] = False

    # 8. Everything else on the map.
    if ground is not None and keep.any():
        idx = np.flatnonzero(keep)
        ok = ground.allows(x[idx], z[idx])
        stats["dropped"]["ground"] = int((~ok).sum())
        keep[idx[~ok]] = False

    # 9. Spacing: of two too close the later goes; trees and bushes first,
    # then stumps, then tufts.
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(pool[idx] == _POOL_TUFT, kind="stable")]
    from services.shrub_lines import _thin

    idx = idx[_thin(x[idx], z[idx], TREE_MIN_SPACING_M)]
    if heights is not None and idx.size:
        y = heights.at(x[idx], z[idx])
        ok = np.isfinite(y)
        idx, y = idx[ok], y[ok]
    else:
        y = np.zeros(idx.size)
    if not idx.size:
        return _EMPTY, stats

    for zi, zn in enumerate(CORRIDOR_ZONES):
        for g, name in enumerate(GROUPS):
            stats["zones"][zn.key][name] = int(((zone[idx] == zi) & (group[idx] == g)).sum())
    stats["planted"] = int(idx.size)
    tilt = TREE_MAX_TILT_DEG
    planted = PlantedForest(
        kind=kind[idx], x=x[idx], y=y, z=z[idx],
        pitch=(u[idx, 5] * 2.0 - 1.0) * tilt,
        yaw=(u[idx, 6] * 2.0 - 1.0) * 180.0,
        roll=(u[idx, 7] * 2.0 - 1.0) * tilt,
        scale=scale[idx],
    )
    return planted, stats


def _empty_stats() -> dict:
    return {
        "lines": 0,
        "forest_ha": 0.0,
        "planted": 0,
        "zones": {z.key: {"forest_ha": 0.0, **{g: 0 for g in GROUPS}} for z in CORRIDOR_ZONES},
        "dropped": {"wires": 0, "pole_foot": 0, "ground": 0},
    }
