"""
Dead wood and understory in a planted forest (forest decoration plan,
phase 1; constants in ``config/forest_decor.py``).

Pure geometry and numpy, like the planter: one forest's planted trees, its
polygon, the ground and a seed in; the same forest with its decoration out.
The same inputs always give the same forest.

What it adds, per forest type:

* **Thinning patches.** A disc where part of the stand was cut: a share of
  its live trees become stumps where they stood (so the patch keeps the
  forest's own spacing and clear ground), with branch piles beside the
  stumps and raspberry in the light.
* **Scattered stumps**, **standing dead** trees and **bushes** (hazel; raspberry
  along the edge), the recipe's own stumps and bushes counted in.
* **Fallen logs** (``GenericEntity``) and **fallen whole trees** (``Tree``),
  laid along the ground line between their two ends. One whose middle is
  off that line by more than the tolerance is dropped, never floated; the
  live trunks its length crosses are taken out.

The ``Tree`` objects join the forest's own trees (written under its
generator, y literal); the logs and branch piles go to their own layer at
an absolute altitude (both measured, gate G1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from config.forest_stands import (
    BUSH_DEPTH_WEIGHTS,
    CLEARCUT,
    CLEARCUT_RASPBERRIES_PER_HA,
    CLEARCUT_STUMPS_PER_HA,
)
from config.forest_decor import (
    BRANCH_GROUND_TOLERANCE_M,
    BRANCH_PILE_KINDS,
    BUSHES_PER_HA,
    DEAD_PER_HA,
    DEAD_SPECIES,
    DEAD_SWAP,
    FALLEN_TREE_EDGE_M,
    FALLEN_TREE_GROUND_TOLERANCE_M,
    FALLEN_TREE_KINDS,
    FALLEN_TREE_ROAD_M,
    FALLEN_TREE_TRIES,
    FALLEN_TREES_PER_HA,
    HAZEL_SPECIES,
    LOG_GROUND_TOLERANCE_M,
    LOG_KINDS,
    LOG_MIN_GAP_M,
    LOG_ROLL_JITTER_DEG,
    LOG_TREE_CLEARANCE_M,
    LOG_TRIES,
    LOGS_PER_HA,
    PATCH_BRANCH_PILE_FROM_STUMP_M,
    PATCH_BRANCH_PILES,
    PATCH_RADIUS_M,
    PATCH_RASPBERRIES,
    PATCH_STUMPS,
    PATCH_THINNING,
    RASPBERRY_EDGE_M,
    RASPBERRY_SHARE,
    RASPBERRY_SPECIES,
    STUMP_PATCH_SHARE,
    STUMP_SPECIES,
    STUMPS_PER_HA,
    DebrisKind,
)
from config.forest_trees import TREE_MAX_TILT_DEG, TREE_MIN_SPACING_M, ForestRecipe, TreeKind
from services.forest_planter import PlantedForest, TerrainHeights

# Every log and branch pile prefab, in one order: ``Debris.kind`` indexes it.
DEBRIS_KINDS: tuple[DebrisKind, ...] = tuple(dict.fromkeys(
    (*LOG_KINDS, *(k for kinds in BRANCH_PILE_KINDS.values() for k in kinds))
))
_DEBRIS_INDEX = {k.reference: i for i, k in enumerate(DEBRIS_KINDS)}

_SALT = 0x5DEAD


@dataclass(frozen=True)
class Debris:
    """Logs and branch piles, as parallel arrays. ``kind`` indexes
    ``DEBRIS_KINDS``; ``y`` is the absolute altitude of the origin."""

    kind: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    scale: np.ndarray

    def __len__(self) -> int:
        return int(self.x.size)

    def take(self, keep) -> "Debris":
        return Debris(*(getattr(self, f)[keep] for f in _FIELDS))


_FIELDS = ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")
EMPTY_DEBRIS = Debris(np.zeros(0, dtype=np.int64), *(np.zeros(0),) * 7)


def concat_debris(parts: Sequence[Debris]) -> Debris:
    parts = [p for p in parts if len(p)]
    if not parts:
        return EMPTY_DEBRIS
    return Debris(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))


@dataclass
class DecoratedForest:
    """One forest with its decoration. ``trees`` holds the planted trees
    (some thinned or swapped) and the decor ``Tree`` objects, ``kind``
    indexing ``recipe.species``."""

    trees: PlantedForest
    recipe: ForestRecipe
    debris: Debris
    counts: dict = field(default_factory=dict)   # what was placed, by role
    by_prefab: dict = field(default_factory=dict)  # decor objects written, by prefab
    patches: int = 0
    dropped_off_ground: int = 0                  # logs and fallen trees not laid
    trees_cut: int = 0                           # live trees made stumps or cleared
    # What placed each decor Tree object: the last len(added_what) rows of
    # ``trees`` are the decoration, in this order.
    added_what: tuple = ()
    dead_swapped_live: int = 0


def tally(added_what, debris: "Debris", dead_swapped_live: int = 0) -> dict[str, int]:
    """What stands, by what placed it: the decor ``Tree`` objects' roles,
    logs and branch piles from the debris, and the dead trees swapped."""
    out: dict[str, int] = {}
    for w in added_what:
        out[w] = out.get(w, 0) + 1
    for k in np.asarray(debris.kind, dtype=np.int64):
        role = "logs" if "T_trunk" in DEBRIS_KINDS[int(k)].path else "branch_piles"
        out[role] = out.get(role, 0) + 1
    if dead_swapped_live:
        out["dead_swapped_live"] = int(dead_swapped_live)
    return dict(sorted(out.items()))


# --- Orientation --------------------------------------------------------------


def axes_to_angles(right: np.ndarray, up: np.ndarray, forward: np.ndarray) -> tuple[float, float, float]:
    """Enfusion ``angles`` (x, y, z in degrees, as a layer writes them) of the
    rotation whose local X, Y and Z axes point along ``right``, ``up`` and
    ``forward`` (world x east, y up, z north).

    Measured with a probe plugin (Workbench 1.9.0.42, 2026-12-15, seven
    angle triples on a log, world transform read back): the rotation is yaw
    (about Y, the compass bearing of local +Z), then pitch (about the turned
    X; positive lifts +Z), then roll (about the turned Z; positive dips +X).
    So forward.y = sin(pitch), and right.y : up.y = -sin(roll) : cos(roll).
    """
    fx, fy, fz = (float(v) for v in forward)
    yaw = math.degrees(math.atan2(fx, fz))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fy))))
    roll = math.degrees(math.atan2(-float(right[1]), float(up[1])))
    return pitch, yaw, roll


def _normal(heights: TerrainHeights, x: float, z: float, d: float = 1.0) -> np.ndarray:
    hx = heights.at(np.array([x + d, x - d]), np.array([z, z]))
    hz = heights.at(np.array([x, x]), np.array([z + d, z - d]))
    n = np.array([-(hx[0] - hx[1]) / (2 * d), 1.0, -(hz[0] - hz[1]) / (2 * d)])
    return n / np.linalg.norm(n)


@dataclass(frozen=True)
class Laid:
    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    roll: float
    worst: float           # largest |ground - bottom line| along the length
    ends: tuple            # the two end points (x, z)


def lay_on_ground(
    x: float, z: float, bearing_deg: float, long_axis: str, end_min: float, end_max: float,
    scale: float, heights: TerrainHeights, roll_jitter_deg: float = 0.0, samples: int = 7,
) -> Optional[Laid]:
    """Lay an object whose long axis runs from ``end_min`` to ``end_max``
    (local metres) along the ground: the axis on the straight line between
    the ground at its two ends, the cross axis level with the slope, the
    origin on that line (where Arland's own logs have theirs).
    ``bearing_deg`` is the compass bearing of the long axis. None where the
    ground under an end is unknown."""
    b = math.radians(bearing_deg)
    d = np.array([math.sin(b), math.cos(b)])           # (east, north)
    along = np.linspace(end_min * scale, end_max * scale, samples)   # along the axis
    t = along
    # The ends are ``along`` apart on the tilted axis, so a shade nearer in
    # plan: find the slope, shorten the plan reach, twice.
    for _ in range(3):
        px, pz = x + d[0] * t, z + d[1] * t
        ground = heights.at(px, pz)
        if not np.all(np.isfinite(ground)):
            return None
        h1, h2 = float(ground[0]), float(ground[-1])
        slope = (h2 - h1) / (t[-1] - t[0])
        t = along / math.sqrt(1.0 + slope * slope)
    t = (px - x) * d[0] + (pz - z) * d[1]
    line = h1 + slope * (t - t[0])
    worst = float(np.max(np.abs(ground - line)))
    y = h1 + slope * (0.0 - t[0])

    axis = np.array([d[0], slope, d[1]])
    axis /= np.linalg.norm(axis)
    n = _normal(heights, x, z)
    up = n - np.dot(n, axis) * axis
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
    up /= np.linalg.norm(up)
    if roll_jitter_deg:
        # Turn about the axis itself: the ends do not move.
        a = math.radians(roll_jitter_deg)
        up = up * math.cos(a) + np.cross(axis, up) * math.sin(a)
    if long_axis == "z":
        forward, right = axis, np.cross(up, axis)
    else:
        right, forward = axis, np.cross(axis, up)
    pitch, yaw, roll = axes_to_angles(right, up, forward)
    ends = ((float(px[0]), float(pz[0])), (float(px[-1]), float(pz[-1])))
    return Laid(x, y, z, pitch, yaw, roll, worst, ends)


def _long_bearing(long_axis: str, yaw: float) -> float:
    """Bearing of the long axis for a heading ``yaw`` (bearing of local +Z)."""
    return yaw if long_axis == "z" else yaw + 90.0


# --- Helpers ------------------------------------------------------------------


def _is_live_tree(kind: TreeKind) -> bool:
    """A standing tree (not a bush, stump or fallen tree): one a thinning
    can cut."""
    p = kind.path.lower()
    return ("/trees/" in p or "/tree/" in p) and "stump" not in p and "fallen" not in p


def _per_ha(recipe: ForestRecipe, test) -> float:
    return sum(k.weight for k in recipe.species if test(k)) / 100.0 * recipe.objects_per_ha


def _is_stump(kind: TreeKind) -> bool:
    return "stump" in kind.path.lower()


def _is_bush(kind: TreeKind) -> bool:
    return "/bushes/" in kind.path.lower() or "/bush/" in kind.path.lower()


def decor_objects_per_ha(generator: str, recipe: Optional[ForestRecipe]) -> float:
    """``Tree`` objects the decoration adds per hectare of a forest planted
    with ``recipe`` by ``generator`` (for the object budget)."""
    if recipe is None or generator not in STUMP_SPECIES:
        return 0.0
    stumps = max(STUMPS_PER_HA - _per_ha(recipe, _is_stump), 0.0)
    bushes = max(BUSHES_PER_HA.get(generator, 0.0) - _per_ha(recipe, _is_bush), 0.0)
    return stumps * (1 - STUMP_PATCH_SHARE) + bushes + DEAD_PER_HA.get(generator, 0.0) \
        + FALLEN_TREES_PER_HA + (PATCH_RASPBERRIES[0] + PATCH_RASPBERRIES[1]) / 2 * _patch_rate(generator, recipe)


def _patch_rate(generator: str, recipe: ForestRecipe) -> float:
    """Thinning patches per hectare: the patch share of the stumps the
    recipe lacks, at the mean number of stumps a patch gets."""
    stumps = max(STUMPS_PER_HA - _per_ha(recipe, _is_stump), 0.0)
    return stumps * STUMP_PATCH_SHARE / ((PATCH_STUMPS[0] + PATCH_STUMPS[1]) / 2)


@dataclass(frozen=True)
class _Part:
    """The part of a forest decorated as ``generator``'s: all of it, or with
    kinds of forest in it (#749) the ground ``own`` says is this part's."""

    generator: str
    recipe: ForestRecipe
    share: float
    own: Callable[[np.ndarray, np.ndarray], np.ndarray]


def _parts(generator: str, recipe: ForestRecipe, stands) -> list[_Part]:
    mix = getattr(stands, "mix", None)
    if mix is None:
        return [_Part(generator, recipe, 1.0, lambda x, z: np.ones(np.size(x), dtype=bool))]
    return [
        _Part(f.generator, f.recipe, f.share, lambda x, z, n=n: mix.family_at(x, z) == n)
        for n, f in enumerate(mix.families) if f.share > 0
    ]


def _uniform_in(area, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    import shapely

    if n <= 0 or area is None or area.is_empty:
        return np.zeros(0), np.zeros(0)
    minx, minz, maxx, maxz = area.bounds
    fill = max(area.area / max((maxx - minx) * (maxz - minz), 1e-9), 1e-4)
    xs, zs, have = [], [], 0
    for _ in range(24):
        batch = int(min(max((n - have) / fill * 1.3 + 32, 64), 2_000_000))
        cx = rng.uniform(minx, maxx, batch)
        cz = rng.uniform(minz, maxz, batch)
        inside = shapely.contains_xy(area, cx, cz)
        xs.append(cx[inside])
        zs.append(cz[inside])
        have += int(inside.sum())
        if have >= n:
            break
    return np.concatenate(xs)[:n], np.concatenate(zs)[:n]


def _uniform_in_class(area, mean: float, rng, stands, cls: int) -> tuple[np.ndarray, np.ndarray]:
    """The points of a uniform scatter over ``area`` (``mean`` of them on
    average) that fall in stands of class ``cls``. The stand is asked
    before the area: it is the cheaper question, and most points fail it."""
    import shapely

    if mean <= 0 or area is None or area.is_empty:
        return np.zeros(0), np.zeros(0)
    minx, minz, maxx, maxz = area.bounds
    fill = area.area / max((maxx - minx) * (maxz - minz), 1e-9)
    if fill < 0.02:
        # A few scraps in a wide box: scatter in the area itself.
        x, z = _uniform_in(area, _poisson(rng, mean), rng)
        here = stands.classes(x, z) == cls
        return x[here], z[here]
    n = _poisson(rng, mean / fill)
    x, z = rng.uniform(minx, maxx, n), rng.uniform(minz, maxz, n)
    here = stands.classes(x, z) == cls
    x, z = x[here], z[here]
    inside = shapely.contains_xy(area, x, z)
    return x[inside], z[inside]


def _poisson(rng, mean: float) -> int:
    return int(rng.poisson(mean)) if mean > 0 else 0


class _Builder:
    """The forest's objects while they are decorated: the planted trees
    (with a keep mask) and the decor objects added, in growing arrays with
    an alive mask and what placed each one, the species tuple growing as
    decor kinds are used."""

    _FIELDS = ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")
    # Decor added since the last KD-tree is searched by brute force; the tree
    # is rebuilt once that tail outgrows this (or a quarter of the tree).
    _RECENT_MAX = 4096

    def __init__(self, trees: PlantedForest, recipe: ForestRecipe, heights, rng):
        self.species: list[TreeKind] = list(recipe.species)
        self.index = {k.reference: i for i, k in enumerate(self.species)}
        self.cols = {f: np.asarray(getattr(trees, f)).copy() for f in self._FIELDS}
        self.keep = np.ones(len(trees), dtype=bool)
        cap = 1024
        self.ex = {f: np.zeros(cap) for f in self._FIELDS}
        self.ex["kind"] = np.zeros(cap, dtype=np.int64)
        self.ex_what = np.zeros(cap, dtype=np.int64)
        self.ex_alive = np.zeros(cap, dtype=bool)
        self.n = 0
        self.whats: list[str] = []
        self.heights = heights
        self.rng = rng
        self._btree = None
        self._etree = None
        self._etree_n = 0

    def kind_of(self, kind: TreeKind) -> int:
        ref = kind.reference
        if ref not in self.index:
            self.index[ref] = len(self.species)
            self.species.append(kind)
        return self.index[ref]

    def _grow(self, need: int) -> None:
        cap = len(self.ex_alive)
        if need <= cap:
            return
        cap = max(need, 2 * cap)
        for f, v in self.ex.items():
            self.ex[f] = np.concatenate([v, np.zeros(cap - len(v), dtype=v.dtype)])
        self.ex_what = np.concatenate([self.ex_what, np.zeros(cap - len(self.ex_what), dtype=np.int64)])
        self.ex_alive = np.concatenate([self.ex_alive, np.zeros(cap - len(self.ex_alive), dtype=bool)])

    def add(self, species: Sequence[TreeKind], x, z, what: str, *, upright=True, angles=None, y=None,
            scale=None):
        """Stand objects of ``species`` (picked by weight) at ``(x, z)``."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        if not x.size or not species:
            return
        if y is None:
            y = self.heights.at(x, z) if self.heights is not None else np.zeros_like(x)
        ok = np.isfinite(y)
        x, z, y = x[ok], z[ok], np.asarray(y)[ok]
        n = x.size
        if not n:
            return
        w = np.array([k.weight for k in species], dtype=np.float64)
        pick = self.rng.choice(len(species), size=n, p=w / w.sum())
        kinds = np.array([self.kind_of(species[i]) for i in pick], dtype=np.int64)
        lo = np.array([species[i].scale_min for i in pick])
        hi = np.array([species[i].scale_max for i in pick])
        if angles is None:
            tilt = TREE_MAX_TILT_DEG if upright else 0.0
            pitch = self.rng.uniform(-tilt, tilt, n)
            yaw = self.rng.uniform(-180.0, 180.0, n)
            roll = self.rng.uniform(-tilt, tilt, n)
        else:
            pitch, yaw, roll = (np.atleast_1d(np.asarray(a, dtype=np.float64))[ok] for a in angles)
        sc = self.rng.uniform(lo, hi)
        if scale is not None:
            sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), (len(ok),))[ok]
        if what not in self.whats:
            self.whats.append(what)
        self._grow(self.n + n)
        sl = slice(self.n, self.n + n)
        for f, v in (("kind", kinds), ("x", x), ("y", y), ("z", z), ("pitch", pitch),
                     ("yaw", yaw), ("roll", roll), ("scale", sc)):
            self.ex[f][sl] = v
        self.ex_what[sl] = self.whats.index(what)
        self.ex_alive[sl] = True
        self.n += n

    # Spacing queries. The planted trees' KD-tree is built once (the keep
    # mask says which still stand); the decor has a KD-tree over what was
    # added up to its last rebuild, and the newer tail is searched directly.

    def _base_tree(self):
        from scipy.spatial import cKDTree

        if self._btree is None:
            self._btree = cKDTree(np.column_stack([self.cols["x"], self.cols["z"]]))
        return self._btree

    def _extra_tree(self):
        from scipy.spatial import cKDTree

        recent = self.n - self._etree_n
        if self._etree is None or recent > max(self._RECENT_MAX, self._etree_n // 4):
            self._etree_n = self.n
            pts = np.column_stack([self.ex["x"][:self.n], self.ex["z"][:self.n]])
            self._etree = cKDTree(pts) if self.n else None
        return self._etree

    def _recent(self) -> np.ndarray:
        """Indices of the live decor added since the last KD-tree."""
        idx = np.arange(self._etree_n, self.n)
        return idx[self.ex_alive[idx]]

    def clear_of(self, x, z, gap: float) -> np.ndarray:
        """True for each ``(x, z)`` no closer than ``gap`` to an object
        standing now or to an earlier kept candidate."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        if not x.size:
            return np.zeros(0, dtype=bool)
        pts = np.column_stack([x, z])
        ok = np.ones(x.size, dtype=bool)
        # Planted trees keep TREE_MIN_SPACING_M apart, decor at least as
        # much: a handful at most lie within ``gap`` of a point.
        k = max(8, int(4 * (gap / TREE_MIN_SPACING_M + 1) ** 2))
        if len(self.keep):
            kk = min(len(self.keep), k)
            d, idx = self._base_tree().query(pts, k=kk, distance_upper_bound=gap)
            d, idx = d.reshape(len(pts), -1), idx.reshape(len(pts), -1)
            found = np.isfinite(d)
            ok &= ~(self.keep[np.minimum(idx, len(self.keep) - 1)] & found).any(axis=1)
        tree = self._extra_tree()
        if tree is not None and self._etree_n:
            kk = min(self._etree_n, k)
            d, idx = tree.query(pts, k=kk, distance_upper_bound=gap)
            d, idx = d.reshape(len(pts), -1), idx.reshape(len(pts), -1)
            found = np.isfinite(d)
            ok &= ~(self.ex_alive[np.minimum(idx, self._etree_n - 1)] & found).any(axis=1)
        recent = self._recent()
        if recent.size:
            from scipy.spatial import cKDTree

            d, _ = cKDTree(np.column_stack([self.ex["x"][recent], self.ex["z"][recent]])).query(
                pts, distance_upper_bound=gap)
            ok &= ~np.isfinite(d)
        if x.size > 1:
            from scipy.spatial import cKDTree

            pairs = cKDTree(pts).query_pairs(gap, output_type="ndarray")
            if pairs.size:
                ok[np.max(pairs, axis=1)] = False
        return ok

    def clear_along(self, a, b, clearance: float) -> int:
        """Take out the planted objects within ``clearance`` of the segment
        ``a``-``b`` (a log's axis): live trees, bushes and stumps alike."""
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        mid, reach = (a + b) / 2, float(np.hypot(*(b - a))) / 2 + clearance
        removed = 0
        if len(self.keep):
            near = np.asarray(self._base_tree().query_ball_point(mid, reach), dtype=np.int64)
            if near.size:
                p = np.column_stack([self.cols["x"][near], self.cols["z"][near]])
                hit = near[_near_segment(p, a, b, clearance) & self.keep[near]]
                self.keep[hit] = False
                removed += int(hit.size)
        tree = self._extra_tree()
        near = np.zeros(0, dtype=np.int64)
        if tree is not None and self._etree_n:
            near = np.asarray(tree.query_ball_point(mid, reach), dtype=np.int64)
        recent = self._recent()
        if recent.size:
            lo, hi = np.minimum(a, b) - clearance, np.maximum(a, b) + clearance
            rx, rz = self.ex["x"][recent], self.ex["z"][recent]
            recent = recent[(rx >= lo[0]) & (rx <= hi[0]) & (rz >= lo[1]) & (rz <= hi[1])]
        near = np.concatenate([near, recent])
        near = near[self.ex_alive[near]] if near.size else near
        if near.size:
            p = np.column_stack([self.ex["x"][near], self.ex["z"][near]])
            gone = near[_near_segment(p, a, b, clearance)]
            self.ex_alive[gone] = False
            removed += int(gone.size)
        return removed

    def _alive(self) -> np.ndarray:
        return np.flatnonzero(self.ex_alive[:self.n])

    def added_by_prefab(self) -> dict[str, int]:
        """The decor ``Tree`` objects standing now, by prefab file name."""
        out: dict[str, int] = {}
        for k, n in zip(*np.unique(self.ex["kind"][self._alive()], return_counts=True)):
            name = self.species[int(k)].path.rsplit("/", 1)[-1]
            out[name] = out.get(name, 0) + int(n)
        return out

    def build(self, recipe: ForestRecipe) -> tuple[PlantedForest, ForestRecipe]:
        alive = self._alive()
        merged = {f: np.concatenate([self.cols[f][self.keep], self.ex[f][alive]]) for f in self._FIELDS}
        merged["kind"] = merged["kind"].astype(np.int64)
        return (
            PlantedForest(**merged),
            ForestRecipe(objects_per_ha=recipe.objects_per_ha, species=tuple(self.species)),
        )


def _near_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray, r: float) -> np.ndarray:
    if not len(p):
        return np.zeros(0, dtype=bool)
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    closest = a + t[:, None] * ab
    return np.hypot(*(p - closest).T) < r


# --- The pass -----------------------------------------------------------------


def fallen_tree_road_zone(roads):
    """The ground too near a road for a fallen tree: ``roads`` (the map's
    road centre lines) grown by the distance, or None without roads."""
    if roads is None or roads.is_empty:
        return None
    return roads.buffer(FALLEN_TREE_ROAD_M)


def decorate_forest(
    trees: PlantedForest,
    recipe: ForestRecipe,
    generator: str,
    forest,
    area,
    heights: Optional[TerrainHeights],
    seed: int,
    *,
    density_factor: float = 1.0,
    debris_factor: float = 1.0,
    keep_off=None,
    roads=None,
    road_zone=None,
    stands=None,
) -> DecoratedForest:
    """Decorate one planted forest.

    ``forest`` is its whole polygon (its outline is the forest's edge),
    ``area`` the plantable part (without the clear ground), both shapely
    geometries in terrain-local metres. ``trees`` were planted in ``area``
    with ``recipe``. ``density_factor`` thins the ``Tree`` objects with the
    forests (the object budget); ``debris_factor`` the logs and branch
    piles (their own cap). ``keep_off`` is the planter's ground mask (the
    carved water beds), ``roads`` a geometry of road centre lines,
    ``road_zone`` what :func:`fallen_tree_road_zone` gives for them (made
    once by a caller with many forests; made here when left out).
    ``stands`` is the forest's ``ForestStands`` when it was planted in
    stands: its clear-felled stands get their stumps and raspberry. Where
    they hold several kinds of forest (#749) each part is decorated as its
    own kind.
    """
    import shapely

    if (generator not in STUMP_SPECIES or heights is None or area is None or area.is_empty
            or not len(trees)):
        return DecoratedForest(trees, recipe, EMPTY_DEBRIS)
    rng = np.random.default_rng((seed ^ _SALT) & 0xFFFFFFFF)
    b = _Builder(trees, recipe, heights, rng)
    ha = area.area / 1e4
    shapely.prepare(area)
    debris: list[Debris] = []
    out = DecoratedForest(trees, recipe, EMPTY_DEBRIS)
    parts = _parts(generator, recipe, stands)

    # 1. Standing dead: the recipe's dead kinds that read as dead (G0) are
    #    swapped for a live sibling, and the forest gets its snags below.
    for part in parts:
        for dead_ref, live in DEAD_SWAP.get(part.generator, {}).items():
            # Two parts' recipes can hold the same prefab, one row each.
            rows = [i for i, k in enumerate(recipe.species) if k.reference == dead_ref]
            if rows:
                hit = np.isin(b.cols["kind"], rows) & part.own(b.cols["x"], b.cols["z"])
                pick = hit & (rng.uniform(0, 1, hit.size) < live[1])
                b.cols["kind"][pick] = b.kind_of(live[0])
                out.dead_swapped_live += int(pick.sum())

    # 2. Thinning patches.
    live_kind = np.array([_is_live_tree(k) for k in b.species])
    spots = []
    for part in parts:
        n_patch = _poisson(rng, _patch_rate(part.generator, part.recipe) * ha * density_factor)
        px, pz = _uniform_in(area, n_patch, rng)
        here = part.own(px, pz)
        spots += [(cx, cz, part.generator) for cx, cz in zip(px[here], pz[here])]
    tx, tz = b.cols["x"], b.cols["z"]
    for cx, cz, patch_generator in spots:
        r = rng.uniform(*PATCH_RADIUS_M)
        near = np.asarray(b._base_tree().query_ball_point((cx, cz), r), dtype=np.int64)
        idx = np.sort(near[b.keep[near] & live_kind[b.cols["kind"][near]]])
        if idx.size < 4:
            continue
        cut = rng.choice(idx, size=int(round(idx.size * rng.uniform(*PATCH_THINNING))), replace=False)
        if not cut.size:
            continue
        out.patches += 1
        out.trees_cut += int(cut.size)
        b.keep[cut] = False
        n_stump = min(int(rng.integers(PATCH_STUMPS[0], PATCH_STUMPS[1] + 1)), cut.size)
        made = cut[:n_stump]
        b.add(STUMP_SPECIES[patch_generator], tx[made], tz[made], "patch_stumps")
        # Branch piles beside the stumps, laid on the ground.
        for _ in range(int(rng.integers(PATCH_BRANCH_PILES[0], PATCH_BRANCH_PILES[1] + 1))):
            s = made[int(rng.integers(made.size))]
            dist = rng.uniform(*PATCH_BRANCH_PILE_FROM_STUMP_M)
            ang = rng.uniform(0, 2 * math.pi)
            bx, bz = tx[s] + dist * math.cos(ang), tz[s] + dist * math.sin(ang)
            pile = _lay_debris(BRANCH_PILE_KINDS[patch_generator], bx, bz, rng, heights, area, keep_off,
                               BRANCH_GROUND_TOLERANCE_M, 0.0)
            if pile is not None and rng.uniform() < debris_factor:
                if b.clear_of(bx, bz, 1.5)[0]:
                    debris.append(pile)
        # Raspberry in the light of the patch.
        n_r = int(rng.integers(PATCH_RASPBERRIES[0], PATCH_RASPBERRIES[1] + 1))
        rr = r * np.sqrt(rng.uniform(0, 1, n_r))
        ra = rng.uniform(0, 2 * math.pi, n_r)
        rx, rz = cx + rr * np.cos(ra), cz + rr * np.sin(ra)
        ok = shapely.contains_xy(area, rx, rz) & b.clear_of(rx, rz, TREE_MIN_SPACING_M)
        ok &= _off(keep_off, rx, rz)
        b.add(RASPBERRY_SPECIES, rx[ok], rz[ok], "patch_raspberry")

    # 3. Scattered stumps, standing dead and bushes, kept off the trees.
    def scatter(part, species, per_ha, what, zone=None):
        zone = area if zone is None else zone
        if zone is None or zone.is_empty or per_ha <= 0 or not species:
            return
        n = _poisson(rng, per_ha * (zone.area / 1e4) * density_factor)
        # A candidate too close to a planted object is dropped; the shortfall
        # is drawn again, twice at most.
        for _ in range(3):
            if n <= 0:
                break
            x, z = _uniform_in(zone, n, rng)
            here = part.own(x, z)
            drawn, x, z = x.size, x[here], z[here]
            ok = b.clear_of(x, z, TREE_MIN_SPACING_M) & _off(keep_off, x, z)
            b.add(species, x[ok], z[ok], what)
            # What is still missing of this part's own, drawn over the whole
            # zone again: as many times more as the part is smaller.
            missed = int(here.sum()) - int(ok.sum())
            n = missed if x.size == drawn else int(round(missed * drawn / max(x.size, 1)))

    def scatter_by(part, species, per_ha, what, weight, heaviest):
        """As ``scatter`` over the whole forest, the same number of objects,
        but each candidate kept by its ``weight(x, z)`` out of ``heaviest``:
        more of them where the weight is high."""
        if per_ha <= 0 or not species:
            return
        n = _poisson(rng, per_ha * ha * part.share * density_factor)
        share = 0.4                     # of the candidates kept; learnt as it goes
        for _ in range(4):
            if n <= 0:
                break
            x, z = _uniform_in(area, int(n / share * 1.15) + 32, rng)
            likely = (rng.uniform(0.0, heaviest, x.size) < weight(x, z)) & part.own(x, z)
            share = max(float(likely.mean()), 0.05) if x.size else share
            x, z = x[likely][:n], z[likely][:n]
            ok = b.clear_of(x, z, TREE_MIN_SPACING_M) & _off(keep_off, x, z)
            b.add(species, x[ok], z[ok], what)
            n -= int(ok.sum())

    edge = depth_weight = None
    for part in parts:
        missing = max(STUMPS_PER_HA - _per_ha(part.recipe, _is_stump), 0.0)
        scatter(part, STUMP_SPECIES[part.generator], missing * (1 - STUMP_PATCH_SHARE),
                "scattered_stumps")
        scatter(part, DEAD_SPECIES.get(part.generator, ()), DEAD_PER_HA.get(part.generator, 0.0),
                "standing_dead")
        bushes = max(BUSHES_PER_HA.get(part.generator, 0.0) - _per_ha(part.recipe, _is_bush), 0.0)
        if bushes <= 0:
            continue
        if edge is None:
            inner = forest.buffer(-RASPBERRY_EDGE_M)
            edge = area.difference(inner) if not inner.is_empty else area
            depth_weight = _bush_depth_weight(forest)
        edge_share = edge.area / max(area.area, 1e-9)
        # Raspberry in the edge strip. Hazel over the whole forest, as many
        # as before but most of them towards the edge, as on Arland and
        # Everon (config.forest_stands.BUSH_DEPTH_WEIGHTS).
        if edge_share > 0:
            scatter(part, RASPBERRY_SPECIES, bushes * RASPBERRY_SHARE / edge_share,
                    "edge_raspberry", zone=edge)
        scatter_by(part, HAZEL_SPECIES, bushes * (1 - RASPBERRY_SHARE), "hazel", depth_weight,
                   max(w for _, w in BUSH_DEPTH_WEIGHTS))

    # 3b. A clear-felled stand: the stumps of what was felled, and raspberry,
    #     at their density per hectare of such stand.
    if stands is not None and stands.clearcut_share > 0:
        x, z = _uniform_in_class(area, CLEARCUT_STUMPS_PER_HA * ha * density_factor, rng, stands,
                                 CLEARCUT)
        ok = b.clear_of(x, z, TREE_MIN_SPACING_M) & _off(keep_off, x, z)
        x, z = x[ok], z[ok]
        for part in parts:
            here = part.own(x, z)
            b.add(STUMP_SPECIES[part.generator], x[here], z[here], "clearcut_stumps")
        x, z = _uniform_in_class(area, CLEARCUT_RASPBERRIES_PER_HA * ha * density_factor, rng,
                                 stands, CLEARCUT)
        ok = b.clear_of(x, z, TREE_MIN_SPACING_M) & _off(keep_off, x, z)
        b.add(RASPBERRY_SPECIES, x[ok], z[ok], "clearcut_raspberry")

    # 4. Fallen whole trees, deep in the stand and away from the roads.
    deep = None
    for part in parts:
        lying = FALLEN_TREE_KINDS.get(part.generator, ())
        if not lying:
            continue
        if deep is None:
            deep = area.intersection(forest.buffer(-FALLEN_TREE_EDGE_M))
            if roads is not None and not roads.is_empty and not deep.is_empty:
                # ``road_zone``: the same buffer made once for the map. Made here
                # per forest it was the whole road network grown again each time
                # (158 s of a 16 km export).
                deep = deep.difference(
                    road_zone if road_zone is not None else fallen_tree_road_zone(roads))
            shapely.prepare(deep)
        wanted = _poisson(rng, FALLEN_TREES_PER_HA * ha * part.share * density_factor)
        placed = 0
        # Over the whole forest, so as many more tries as this part is smaller.
        tries = int(round(wanted * FALLEN_TREE_TRIES / part.share))
        spots = _uniform_in(deep, tries, rng) if wanted else (np.zeros(0),) * 2
        here = part.own(*spots)
        for x, z in zip(spots[0][here], spots[1][here]):
            if placed >= wanted:
                break
            x, z = np.array([x]), np.array([z])
            w = np.array([k.kind.weight for k in lying])
            k = lying[int(rng.choice(len(lying), p=w / w.sum()))]
            scale = rng.uniform(k.kind.scale_min, k.kind.scale_max)
            bearing = rng.uniform(0, 360)
            laid = lay_on_ground(float(x[0]), float(z[0]), bearing, k.long_axis,
                                 k.end_min, k.end_max, scale, heights)
            if laid is not None and k.max_pitch_deg is not None and abs(laid.pitch) > k.max_pitch_deg:
                # Too steep for this prefab (see LyingTree): one without the
                # limit, on the same spot and bearing, if the forest has one.
                free = [j for j in lying if j.max_pitch_deg is None]
                laid = None
                if free:
                    wf = np.array([j.kind.weight for j in free])
                    k = free[int(rng.choice(len(free), p=wf / wf.sum()))]
                    scale = rng.uniform(k.kind.scale_min, k.kind.scale_max)
                    laid = lay_on_ground(float(x[0]), float(z[0]), bearing, k.long_axis,
                                         k.end_min, k.end_max, scale, heights)
            if laid is None or laid.worst > FALLEN_TREE_GROUND_TOLERANCE_M or not _lies_clear(laid.ends, area, keep_off):
                out.dropped_off_ground += 1
                continue
            out.trees_cut += b.clear_along(laid.ends[0], laid.ends[1], LOG_TREE_CLEARANCE_M)
            b.add((k.kind,), laid.x, laid.z, "fallen_trees", y=np.array([laid.y]),
                  angles=([laid.pitch], [laid.yaw], [laid.roll]), scale=scale)
            placed += 1

    # 5. Fallen logs, isolated, on the ground.
    wanted = _poisson(rng, LOGS_PER_HA * ha * debris_factor)
    logs: list[tuple[float, float]] = []
    log_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    spots = _uniform_in(area, wanted * LOG_TRIES, rng) if wanted else (np.zeros(0),) * 2
    for x, z in zip(*spots):
        if len(logs) >= wanted:
            break
        x, z = float(x), float(z)
        cell = (int(x // LOG_MIN_GAP_M), int(z // LOG_MIN_GAP_M))
        if any(math.hypot(x - a, z - c) < LOG_MIN_GAP_M
               for i in (-1, 0, 1) for j in (-1, 0, 1)
               for a, c in log_cells.get((cell[0] + i, cell[1] + j), ())):
            continue
        laid = _lay_debris(LOG_KINDS, x, z, rng, heights, area, keep_off, LOG_GROUND_TOLERANCE_M,
                           LOG_ROLL_JITTER_DEG, keep_laid=True)
        if laid is None:
            out.dropped_off_ground += 1
            continue
        log, ends = laid
        out.trees_cut += b.clear_along(ends[0], ends[1], LOG_TREE_CLEARANCE_M)
        debris.append(log)
        logs.append((x, z))
        log_cells.setdefault(cell, []).append((x, z))

    planted, combined = b.build(recipe)
    out.trees, out.recipe = planted, combined
    out.debris = concat_debris(debris)
    out.added_what = tuple(b.whats[int(w)] for w in b.ex_what[b._alive()])
    out.counts = tally(out.added_what, out.debris, out.dead_swapped_live)
    out.by_prefab = b.added_by_prefab()
    for k in np.asarray(out.debris.kind, dtype=np.int64):
        name = DEBRIS_KINDS[int(k)].path.rsplit("/", 1)[-1]
        out.by_prefab[name] = out.by_prefab.get(name, 0) + 1
    return out


def _bush_depth_weight(forest):
    """``weight(x, z)``: a bush's weight by how deep in the forest it stands
    (BUSH_DEPTH_WEIGHTS), from the forest's outline shrunk to each depth."""
    import shapely

    inner = []
    for depth, _ in BUSH_DEPTH_WEIGHTS[:-1]:
        shrunk = forest.buffer(-depth, quad_segs=2)
        if shrunk.is_empty:
            break
        shapely.prepare(shrunk)
        inner.append(shrunk)
    weights = np.array([w for _, w in BUSH_DEPTH_WEIGHTS], dtype=np.float64)

    def weight(x, z) -> np.ndarray:
        # The deepest outline first: a point inside it is inside the others,
        # and in a large forest that is most points.
        band = np.zeros(np.size(x), dtype=np.int64)
        left = np.arange(np.size(x))
        for depth in range(len(inner), 0, -1):
            if not left.size:
                break
            inside = shapely.contains_xy(inner[depth - 1], x[left], z[left])
            band[left[inside]] = depth
            left = left[~inside]
        return weights[band]

    return weight


def _off(keep_off, x, z) -> np.ndarray:
    if keep_off is None or not np.size(x):
        return np.ones(np.size(x), dtype=bool)
    return ~keep_off.touches(x, z)


def _segment_points(a, b, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Points every ``step`` metres or closer along the segment ``a``-``b``,
    both ends included."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    n = max(2, int(math.ceil(float(np.hypot(*(b - a))) / step)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def axis_ends(long_axis: str, end_min: float, end_max: float, x: float, z: float, yaw: float,
              scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """The two ends (x, z) of a lying object's long axis, in plan."""
    b = math.radians(_long_bearing(long_axis, yaw))
    dx, dz = math.sin(b), math.cos(b)
    return ((x + dx * end_min * scale, z + dz * end_min * scale),
            (x + dx * end_max * scale, z + dz * end_max * scale))


def lying_axes(trees: PlantedForest, species, debris: "Debris"):
    """``(tree_rows, debris_rows, ends)``: every fallen tree among ``trees``
    and every log and branch pile, with its long axis' two ends."""
    lying = {t.kind.reference: t for kinds in FALLEN_TREE_KINDS.values() for t in kinds}
    tree_rows, debris_rows, ends = [], [], []
    refs = [k.reference for k in species]
    for i in np.flatnonzero(np.isin(np.asarray(trees.kind), [j for j, r in enumerate(refs) if r in lying])):
        t = lying[refs[int(trees.kind[i])]]
        tree_rows.append(int(i))
        ends.append(axis_ends(t.long_axis, t.end_min, t.end_max, float(trees.x[i]), float(trees.z[i]),
                              float(trees.yaw[i]), float(trees.scale[i])))
    for i in range(len(debris)):
        k = DEBRIS_KINDS[int(debris.kind[i])]
        debris_rows.append(i)
        ends.append(axis_ends(k.long_axis, k.end_min, k.end_max, float(debris.x[i]), float(debris.z[i]),
                              float(debris.yaw[i]), float(debris.scale[i])))
    return tree_rows, debris_rows, ends


def _lies_clear(ends, area, keep_off) -> bool:
    """Does the whole axis ``ends[0]``-``ends[1]`` lie on the plantable
    ground: inside ``area`` (a track, stream, building or pole strip cut
    out of it is crossed by no part of it) and off the flagged ground?"""
    import shapely
    from shapely.geometry import LineString

    if not shapely.covers(area, LineString([ends[0], ends[1]])):
        return False
    if keep_off is None:
        return True
    x, z = _segment_points(ends[0], ends[1])
    return bool(np.all(_off(keep_off, x, z)))


def _lay_debris(kinds, x, z, rng, heights, area, keep_off, tolerance, roll_jitter, keep_laid=False):
    """One log or branch pile at ``(x, z)``, laid on the ground; None where
    it does not lie flat enough or an end leaves the plantable ground."""
    w = np.array([k.weight for k in kinds], dtype=np.float64)
    k = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
    scale = float(rng.uniform(k.scale_min, k.scale_max))
    yaw = float(rng.uniform(-180.0, 180.0))
    laid = lay_on_ground(x, z, _long_bearing(k.long_axis, yaw), k.long_axis, k.end_min, k.end_max,
                         scale, heights, roll_jitter_deg=float(rng.uniform(-roll_jitter, roll_jitter)))
    if laid is None or laid.worst > tolerance or not _lies_clear(laid.ends, area, keep_off):
        return None
    one = Debris(np.array([_DEBRIS_INDEX[k.reference]]), np.array([laid.x]), np.array([laid.y]),
                 np.array([laid.z]), np.array([laid.pitch]), np.array([laid.yaw]),
                 np.array([laid.roll]), np.array([scale]))
    return (one, laid.ends) if keep_laid else one


def render_debris(debris: Debris) -> list[str]:
    """One top-level entity per log or branch pile. ``coords`` y is the
    absolute altitude: these prefabs are not RELATIVE_Y (G1)."""
    from config.forest_decor import DEBRIS_ENTITY_CLASS

    out: list[str] = []
    order = np.lexsort((debris.x, debris.z, debris.kind)) if len(debris) else []
    for i in order:
        k = DEBRIS_KINDS[int(debris.kind[i])]
        out.append(
            f'{DEBRIS_ENTITY_CLASS} : "{k.reference}" {{\n'
            f" coords {debris.x[i]:.3f} {debris.y[i]:.3f} {debris.z[i]:.3f}\n"
            f" angles {debris.pitch[i]:.3f} {debris.yaw[i]:.3f} {debris.roll[i]:.3f}\n"
            f" scale {debris.scale[i]:.3f}\n"
            "}"
        )
    return out
