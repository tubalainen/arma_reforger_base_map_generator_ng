"""
The stands of a forest: how dense each part of it is planted and with what
(config.forest_stands has the figures and where they come from).

Pure numpy and shapely, no IO, no clock. A stand is a cell of a jittered
lattice laid over the country's projected coordinates, so the same ground is
the same stand whatever map it is on. Each cell is dealt a class (mature,
thinning, young, clear-felled); mapped bare rock and mapped wooded wetland
overrule it. Within a stand the density drifts a little. In Sweden the young
and the clear-felled ground is real (#750, services.forest_stage_source), and
so is what each part of a forest is made of (#749, services.forest_types).

``ForestStands`` is what the planter is handed for one forest: the level it
is planted at, and for any point its relative density and its class.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np

from config.forest_stands import (
    CLEARCUT,
    FOREST_LIVE_TREES_PER_HA,
    ROCK,
    STAND_CLASSES,
    STAND_CLUMP,
    STAND_CLUMP_GRAIN_M,
    STAND_GRAIN_M,
    STAND_SEED,
    STAND_SMALL_FOREST_AS,
    STAND_SMALL_FOREST_HA,
    SWAMP,
    YOUNG,
)
from config.forest_trees import TALL_TREE_STAGE, ForestRecipe, TreeKind

_TALL = re.compile(r"_(\d)[a-z]*\.et$")
_STAGE = re.compile(r"t_[a-z_]+?_(\d)[a-z]*\.et$")
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


def growth_stage(kind: TreeKind) -> Optional[int]:
    """The growth stage in a tree prefab's name (0 a sapling, 3 a grown
    tree); None for a bush, a stump or anything else without one."""
    path = kind.path.lower()
    name = path.rsplit("/", 1)[-1]
    if "/trees/" not in path or "stump" in name or "fallen" in name:
        return None
    m = _STAGE.match(name)
    return min(int(m.group(1)), 3) if m else None


def is_tall_tree(kind: TreeKind) -> bool:
    """Whether ``kind`` is a medium or grown tree standing up, live or dead
    (#861). By the prefab's name alone: the dead trees lie outside the folder
    ``growth_stage`` reads, and have no stage there."""
    name = kind.path.lower().rsplit("/", 1)[-1]
    if not name.startswith("t_") or "stump" in name or "fallen" in name:
        return False
    m = _TALL.search(name)
    return bool(m) and int(m.group(1)) >= TALL_TREE_STAGE


def live_trees_per_ha(recipe: ForestRecipe) -> float:
    """The recipe's live trees per hectare (the species with a growth stage)."""
    total = sum(k.weight for k in recipe.species)
    if total <= 0:
        return 0.0
    live = sum(k.weight for k in recipe.species if growth_stage(k) is not None)
    return recipe.objects_per_ha * live / total


def level_objects_per_ha(recipe: ForestRecipe) -> float:
    """Objects per hectare of a closed stand planted with ``recipe``: the
    recipe's own density, thinned as a whole until its live trees are at
    most FOREST_LIVE_TREES_PER_HA."""
    live = live_trees_per_ha(recipe)
    if live <= FOREST_LIVE_TREES_PER_HA:
        return float(recipe.objects_per_ha)
    return recipe.objects_per_ha * FOREST_LIVE_TREES_PER_HA / live


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser."""
    with np.errstate(over="ignore"):
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(31))


def _cell_hash(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        return _mix(i.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
                    ^ j.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
                    ^ (np.uint64(seed) & _MASK))


def _unit(h: np.ndarray) -> np.ndarray:
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def stand_draw(x, z, grain_m: float = STAND_GRAIN_M, seed: int = STAND_SEED) -> np.ndarray:
    """A number in [0, 1) for each ``(x, z)``, the same for every point of
    one stand: the draw of the nearest of the lattice's jittered points."""
    gx = np.asarray(x, dtype=np.float64) / grain_m
    gz = np.asarray(z, dtype=np.float64) / grain_m
    i0, j0 = np.floor(gx).astype(np.int64), np.floor(gz).astype(np.int64)
    best = np.full(gx.shape, np.inf)
    draw = np.zeros(gx.shape)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = i0 + di, j0 + dj
            h = _cell_hash(i, j, seed)
            px = i + _unit(h)
            pz = j + _unit(_mix(h ^ np.uint64(0xA5A5A5A5A5A5A5A5)))
            d = (gx - px) ** 2 + (gz - pz) ** 2
            nearer = d < best
            best = np.where(nearer, d, best)
            draw = np.where(nearer, _unit(_mix(h ^ np.uint64(0x3C3C3C3C3C3C3C3C))), draw)
    return draw


def _mosaic():
    shares = np.array([c.share for c in STAND_CLASSES], dtype=np.float64)
    shares = shares / shares.sum()
    density = np.array([c.density for c in STAND_CLASSES], dtype=np.float64)
    return shares, density


def _relative_density() -> np.ndarray:
    """Each class's density relative to the mean of the mosaic, so that a
    large forest is planted at the level on average."""
    shares, density = _mosaic()
    return density / float((shares * density).sum())


def _grown_remap() -> np.ndarray:
    """Class to class, with the young and the clear-felled made grown."""
    remap = np.arange(len(STAND_CLASSES))
    for a, b in STAND_SMALL_FOREST_AS.items():
        remap[a] = b
    return remap


def mean_relative_density(small: bool) -> float:
    """What a forest with no mapped rock or wetland is planted at on
    average, relative to the level: 1 for a large one, a little more for a
    small one (it has no clear-felled stand)."""
    shares, _ = _mosaic()
    rel = _relative_density()
    cls = np.arange(len(STAND_CLASSES))
    if small:
        cls = np.array([STAND_SMALL_FOREST_AS.get(int(c), int(c)) for c in cls])
    return float((shares * rel[cls]).sum())


def mosaic_classes(x, y, small: bool = False, seed: int = STAND_SEED, stages=None) -> np.ndarray:
    """The stand class the mosaic deals each point, ``(x, y)`` in the
    country's projected metres, before any mapped rock or wetland. ``small``:
    as in a forest under STAND_SMALL_FOREST_HA, which has no young and no
    clear-felled stand.

    ``stages`` (a ``services.forest_stage_source.StageGrid``, #750): where it
    has data, the young and the clear-felled ground is what it says, in a
    small forest too, and the mosaic deals mature against thinning only."""
    shares, _ = _mosaic()
    grown = _grown_remap()
    draw = stand_draw(x, y, STAND_GRAIN_M, seed)
    cls = np.searchsorted(np.cumsum(shares)[:-1], draw, side="right")
    dealt = grown[cls] if small else cls
    if stages is not None:
        from services.forest_stage_source import STAGE_CLEARCUT, STAGE_GROWN, STAGE_YOUNG

        code = stages.at(x, y)
        dealt = np.select(
            [code == STAGE_GROWN, code == STAGE_YOUNG, code == STAGE_CLEARCUT],
            [grown[cls], YOUNG, CLEARCUT], default=dealt)
    return dealt.astype(np.int64)


def class_weights(species: Sequence[TreeKind], shift=()) -> np.ndarray:
    """One row per stand class: the probability of each of ``species`` there.
    The live trees keep their share of the stand; the class moves it between
    growth stages and genera. A class that would leave no tree keeps the
    recipe's own mix. ``shift``: a further ``(genus, factor)`` for every class
    (a kind of forest, config.forest_types)."""
    base = np.array([k.weight for k in species], dtype=np.float64)
    stages = [growth_stage(k) for k in species]
    names = [k.path.rsplit("/", 1)[-1].lower() for k in species]
    tree = np.array([s is not None for s in stages])
    out = np.empty((len(STAND_CLASSES), len(species)))
    for c, cls in enumerate(STAND_CLASSES):
        mult = np.ones(len(species))
        for n, (stage, name) in enumerate(zip(stages, names)):
            if stage is None:
                continue
            mult[n] = cls.stage[stage]
            for genus, factor in (*cls.genus, *shift):
                if genus in name:
                    mult[n] *= factor
        w = base * mult
        moved, kept = float(w[tree].sum()), float(base[tree].sum())
        if moved > 0:
            w[tree] *= kept / moved
        else:
            w = base.copy()
        out[c] = w / w.sum() if w.sum() > 0 else np.full(len(species), 1.0 / max(len(species), 1))
    return out


class ForestStands:
    """One forest's stands.

    ``origin`` is the terrain's south-west corner in projected metres (the
    mosaic is anchored there, not to the map); ``rock`` and ``swamp`` are
    shapely geometries in terrain-local metres of the mapped bare rock and
    wooded wetland that reach this forest, or None. ``stages`` (#750): the
    real growth stages, and ``area`` the forest's ground in terrain-local
    metres, to know how much of each it holds. ``types`` (#749, a
    ``services.forest_types.TypeGrid``): what the forest is made of at each
    spot; ``generator`` is then its outline's own kind, and ``mix`` holds the
    recipes it is planted with.
    """

    def __init__(self, recipe: ForestRecipe, area_ha: float, origin=(0.0, 0.0), rock=None,
                 swamp=None, seed: int = STAND_SEED, stages=None, area=None,
                 types=None, generator: Optional[str] = None):
        import shapely

        self.objects_per_ha = level_objects_per_ha(recipe)
        self.small = area_ha < STAND_SMALL_FOREST_HA
        self._origin = (float(origin[0]), float(origin[1]))
        self._seed = int(seed)
        self._rel = _relative_density()
        remap = _grown_remap() if self.small else np.arange(len(STAND_CLASSES))
        self._stages = stages
        self._rock = rock if rock is not None and not rock.is_empty else None
        self._swamp = swamp if swamp is not None and not swamp.is_empty else None
        for geom in (self._rock, self._swamp):
            if geom is not None:
                shapely.prepare(geom)
        self.peak = float(self._rel[np.unique(remap)].max()
                          if self._rock is None and self._swamp is None
                          else self._rel.max()) * (1.0 + STAND_CLUMP)
        self.mean = mean_relative_density(self.small)
        # The share of the forest that is clear-felled ground.
        shares, _ = _mosaic()
        self.clearcut_share = 0.0 if self.small else float(shares[CLEARCUT])
        # #750: the share of it under each code of the stage grid.
        self.stage_shares: Optional[np.ndarray] = None
        if stages is not None:
            self._read_stages(area)
        # #749: the kinds of forest in it, or None: one recipe throughout.
        self.mix = None
        if types is not None and generator:
            shares = types.shares(area, self._origin)
            if shares[1:].any():
                from services.forest_types import ForestMix

                self.mix = ForestMix(types, generator, shares, self._origin)
                self.peak *= float(self.mix.density.max())
                self.mean *= self.mix.mean
        self._weights: dict[int, np.ndarray] = {}

    def _read_stages(self, area) -> None:
        """The mean, the peak and the clear-felled share with real stages."""
        from services.forest_stage_source import (
            STAGE_CLEARCUT, STAGE_GROWN, STAGE_YOUNG, UNKNOWN,
        )

        share = self._stages.shares(area, self._origin)
        self.stage_shares = share
        self.mean = float(share[UNKNOWN] * self.mean
                          + share[STAGE_GROWN] * mean_relative_density(True)
                          + share[STAGE_YOUNG] * self._rel[YOUNG]
                          + share[STAGE_CLEARCUT] * self._rel[CLEARCUT])
        self.clearcut_share = float(share[UNKNOWN] * self.clearcut_share + share[STAGE_CLEARCUT])
        if share[STAGE_YOUNG] > 0:
            self.peak = max(self.peak, float(self._rel[YOUNG]) * (1.0 + STAND_CLUMP))

    def classes(self, x, z) -> np.ndarray:
        """The stand class index at each terrain-local ``(x, z)``."""
        import shapely

        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        cls = mosaic_classes(x + self._origin[0], z + self._origin[1], self.small, self._seed,
                             self._stages)
        if self._swamp is not None and x.size:
            cls = np.where(shapely.contains_xy(self._swamp, x, z), SWAMP, cls)
        if self._rock is not None and x.size:
            cls = np.where(shapely.contains_xy(self._rock, x, z), ROCK, cls)
        return cls.astype(np.int64)

    def at(self, x, z) -> tuple[np.ndarray, np.ndarray]:
        """``(relative density, class)`` at each ``(x, z)``: the density a
        point is planted at as a share of the level, and what ``pick_kinds``
        picks by: its stand class, plus the number of classes times its kind
        of forest (0 without #749's kinds)."""
        from services.forest_planter import patch_field

        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        cls = self.classes(x, z)
        drift = patch_field(x + self._origin[0], z + self._origin[1], STAND_CLUMP_GRAIN_M,
                            self._seed ^ 0x9E3779B9)
        relative = self._rel[cls] * (1.0 + STAND_CLUMP * (2.0 * drift - 1.0))
        if self.mix is None:
            return relative, cls
        code = self.mix.codes(x, z)
        return relative * self.mix.density[code], cls + len(STAND_CLASSES) * code

    def pick_kinds(self, species: Sequence[TreeKind], cls: np.ndarray, rng) -> np.ndarray:
        """An index into ``species`` for each point, by its stand class (and
        kind of forest: ``species`` is then the mix's own)."""
        key = id(species)
        if key not in self._weights:
            self._weights[key] = (
                class_weights(species) if self.mix is None else
                np.vstack([self.mix.weights(c) for c in range(len(self.mix.shares))]))
        weights = self._weights[key]
        kind = np.zeros(cls.size, dtype=np.int64)
        for c in np.unique(cls):
            here = cls == c
            kind[here] = rng.choice(len(species), size=int(here.sum()), p=weights[int(c)])
        return kind
