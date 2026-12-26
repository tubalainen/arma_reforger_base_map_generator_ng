"""
The project generator's side of the forest decoration (phase 1 of the forest
decoration plan): dead wood and understory in each planted forest
(``services.forest_decor``), the ``Tree`` objects written under the forest's
generator with its trees, the logs and branch piles in ``forest_decor.layer``.

A mixin of ``EnfusionProjectGenerator``, kept in its own file so that the
generator carries only the calls. Every failure is non-fatal: a forest that
cannot be decorated keeps its trees as planted.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config.forest_decor import (
    DECOR_FOREST_GENERATORS,
    DECOR_MAX_OBJECTS,
    FOREST_DECOR,
    LOGS_PER_HA,
    PATCH_BRANCH_PILES,
)

logger = logging.getLogger(__name__)

FOREST_DECOR_LAYER = "forest_decor.layer"


class ForestDecorPlanting:
    """Needs from the generator: ``map_name``, ``_road_lines_written``,
    ``stones`` and ``_keep_trees_off_stones``."""

    forest_decor: bool

    def _reset_forest_decor(self) -> None:
        self.forest_decor_debris = []
        self.forest_decor_counts: dict[str, int] = {}
        self.forest_decor_by_prefab: dict[str, int] = {}
        self.forest_decor_tree_objects = 0
        self.forest_decor_forests = 0
        self.forest_decor_ha = 0.0
        self.forest_decor_patches = 0
        self.forest_decor_trees_cut = 0
        self.forest_decor_dropped = 0
        self.forest_decor_failed = 0
        self.forest_decor_layer_failed = False
        self.forest_decor_debris_count = 0
        self.forest_decor_debris_factor = 1.0
        self._decor_roads = None
        self._decor_road_zone = None

    def _forest_decor_on(self) -> bool:
        return bool(FOREST_DECOR and getattr(self, "forest_decor", True))

    def _decor_trees_per_ha(self, forest: dict) -> float:
        """The decor ``Tree`` objects per hectare this forest will get, for
        the object budget (they are thinned with the forests)."""
        if not self._forest_decor_on() or forest.get("generator") not in DECOR_FOREST_GENERATORS:
            return 0.0
        from services.forest_decor import decor_objects_per_ha

        mix = getattr(forest.get("stands"), "mix", None)
        if mix is not None:         # #749: each part as its own kind of forest
            return sum(f.share * decor_objects_per_ha(f.generator, f.recipe) for f in mix.families)
        return decor_objects_per_ha(forest.get("generator"), forest.get("recipe"))

    def _prepare_forest_decor(self, pending: list[dict]) -> None:
        """Before the forests are planted: the debris budget and the roads."""
        self._reset_forest_decor()
        if not self._forest_decor_on():
            return
        ha = sum(
            f["area"].area / 1e4 for f in pending
            if f.get("area") is not None and f.get("generator") in DECOR_FOREST_GENERATORS
        )
        wanted = ha * (LOGS_PER_HA + 0.5 * sum(PATCH_BRANCH_PILES) * 0.5)
        self.forest_decor_debris_factor = min(1.0, DECOR_MAX_OBJECTS / wanted) if wanted > 0 else 1.0
        try:
            from shapely.geometry import LineString, MultiLineString

            lines = [LineString(c) for _, c in (getattr(self, "_road_lines_written", None) or [])
                     if c is not None and len(c) >= 2]
            self._decor_roads = MultiLineString(lines) if lines else None
        except Exception:  # noqa: BLE001 - without roads the fallen trees keep to the edge rule only
            logger.warning("Road lines for the forest decoration could not be read", exc_info=True)
            self._decor_roads = None
        self._decor_road_zone = None

    def _decorate(self, forest: dict, trees, heights, water_beds, density_factor: float):
        """``(trees, recipe)`` for one forest, with its decoration. The
        forest's own trees and recipe when it gets none or the step fails."""
        recipe = forest["recipe"]
        if (not self._forest_decor_on() or forest.get("generator") not in DECOR_FOREST_GENERATORS
                or not len(trees)):
            return trees, recipe
        try:
            from shapely.geometry import Polygon

            from services.forest_decor import decorate_forest, fallen_tree_road_zone
            from services.forest_planter import forest_seed

            if self._decor_road_zone is None and self._decor_roads is not None:
                self._decor_road_zone = fallen_tree_road_zone(self._decor_roads)

            polygon = Polygon(forest["ring"], [h for h in forest["holes"] if len(h) >= 4])
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            done = decorate_forest(
                trees, recipe, forest["generator"], polygon, forest["area"], heights,
                forest_seed(forest.get("name") or forest["token"], f"decor|{self.map_name}"),
                density_factor=density_factor,
                debris_factor=self.forest_decor_debris_factor,
                keep_off=water_beds,
                roads=self._decor_roads,
                road_zone=self._decor_road_zone,
                stands=forest.get("stands"),
            )
            planted, debris, by_prefab, counts = self._decor_off_stones(done)
        except Exception:  # noqa: BLE001 - one forest's decoration must not cost its trees
            logger.warning(f"Forest {forest.get('name') or forest.get('token')} was not decorated",
                           exc_info=True)
            self.forest_decor_failed += 1
            return trees, recipe
        self.forest_decor_forests += 1
        self.forest_decor_ha += float(forest["area"].area) / 1e4
        self.forest_decor_debris.append(debris)
        self.forest_decor_patches += done.patches
        self.forest_decor_trees_cut += done.trees_cut
        self.forest_decor_dropped += done.dropped_off_ground
        for k, v in counts.items():
            self.forest_decor_counts[k] = self.forest_decor_counts.get(k, 0) + int(v)
        for k, v in by_prefab.items():
            self.forest_decor_by_prefab[k] = self.forest_decor_by_prefab.get(k, 0) + int(v)
        self.forest_decor_tree_objects += sum(
            v for k, v in by_prefab.items() if not _is_debris_name(k)
        )
        return planted, done.recipe

    def _decor_off_stones(self, done):
        """The decorated forest's trees and debris off the large stones
        (#422): an upright object by where it stands, a log, branch pile or
        fallen tree by its whole length. Returns ``(trees, debris,
        by_prefab, counts)``, the counts of what is left."""
        from services.forest_decor import DEBRIS_KINDS, tally
        from services.forest_planter import PlantedForest

        trees, debris = done.trees, done.debris
        # Filter the row numbers alongside: the stones' filter keeps order.
        rows = PlantedForest(trees.kind, trees.x, np.zeros(len(trees)), trees.z,
                             trees.pitch, trees.yaw, trees.roll, np.arange(len(trees), dtype=np.float64))
        kept = self._keep_trees_off_stones(rows).scale.astype(np.int64)
        # #861: a standing dead tree, or a dead one swapped for a live.
        near = self._near_a_wall(trees, done.recipe.species)
        if near.any():
            self.trees_kept_off_walls += int(near[kept].sum())
            kept = kept[~near[kept]]
        tree_hit, debris_keep = self._lying_on_stones(trees, done.recipe.species, debris)
        if tree_hit:
            kept = kept[~np.isin(kept, list(tree_hit))]
        planted = trees if len(kept) == len(trees) else PlantedForest(*(
            getattr(trees, f)[kept] for f in ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")))
        if debris_keep is not None and not debris_keep.all():
            debris = debris.take(debris_keep)
        start = len(trees) - len(done.added_what)
        added = kept[kept >= start]
        added_what = [done.added_what[int(r) - start] for r in added]
        by_prefab: dict[str, int] = {}
        names = [k.path.rsplit("/", 1)[-1] for k in done.recipe.species]
        for kind in trees.kind[added]:
            by_prefab[names[int(kind)]] = by_prefab.get(names[int(kind)], 0) + 1
        for kind in np.asarray(debris.kind, dtype=np.int64):
            name = DEBRIS_KINDS[int(kind)].path.rsplit("/", 1)[-1]
            by_prefab[name] = by_prefab.get(name, 0) + 1
        return planted, debris, by_prefab, tally(added_what, debris, done.dead_swapped_live)

    def _lying_on_stones(self, trees, species, debris):
        """``(fallen tree rows on a stone, debris keep mask or None)``: an
        object is on a stone when any point of its long axis is."""
        if self.stones is None or not len(self.stones):
            return set(), None
        from services.forest_decor import _segment_points, lying_axes

        xz, radius, stone_tree = self._large_stone_index()
        if not len(xz):
            return set(), None
        tree_rows, debris_rows, ends = lying_axes(trees, species, debris)
        if not ends:
            return set(), None
        reach = float(np.max(radius)) + 0.5
        hit = []
        for a, b in ends:
            x, z = _segment_points(a, b)
            near = stone_tree.query_ball_point(np.column_stack([x, z]), reach)
            on = False
            for p, idx in enumerate(near):
                if idx and np.any(np.hypot(xz[idx, 0] - x[p], xz[idx, 1] - z[p]) < radius[idx] + 0.5):
                    on = True
                    break
            hit.append(on)
        hit = np.array(hit, dtype=bool)
        tree_hit = {r for r, h in zip(tree_rows, hit[:len(tree_rows)]) if h}
        keep = np.ones(len(debris), dtype=bool)
        keep[np.array(debris_rows, dtype=np.int64)[hit[len(tree_rows):]]] = False
        return tree_hit, keep

    def _generate_forest_decor_layer(self) -> Optional[str]:
        """The logs and branch piles, one top-level entity each, or None
        when there are none (the file is then not written). Non-fatal: on
        an error the map gets no forest_decor.layer, the summary no debris."""
        if not self._forest_decor_on():
            return None
        try:
            from services.forest_decor import concat_debris, render_debris

            debris = concat_debris(getattr(self, "forest_decor_debris", None) or [])
            if not len(debris):
                self.forest_decor_debris_count = 0
                return None
            head = (
                "// Forest decoration (phase 1): fallen logs and branch piles in the\n"
                f"// planted forests, {len(debris)} objects. GenericEntity prefabs are not\n"
                "// RELATIVE_Y: coords y is the altitude. Each is laid along the ground\n"
                "// line between its two ends. Stumps, snags, fallen trees and bushes\n"
                "// are Tree objects, written under each forest generator in vegetation.layer.\n"
            )
            text = head + "\n".join(render_debris(debris)) + "\n"
        except Exception:  # noqa: BLE001 - the logs must not cost the map
            logger.warning("forest_decor.layer could not be written", exc_info=True)
            self.forest_decor_debris_count = 0
            self.forest_decor_layer_failed = True
            self.forest_decor_by_prefab = {k: v for k, v in self.forest_decor_by_prefab.items()
                                           if not _is_debris_name(k)}
            self.forest_decor_counts = {k: v for k, v in self.forest_decor_counts.items()
                                        if k not in ("logs", "branch_piles")}
            return None
        self.forest_decor_debris_count = len(debris)
        return text

    def forest_decor_summary(self) -> dict:
        """What the forest decoration wrote, for metadata.json and the
        manifest. Valid after ``generate_all``."""
        debris = int(getattr(self, "forest_decor_debris_count", 0) or 0)
        tree_objects = int(getattr(self, "forest_decor_tree_objects", 0) or 0)
        return {
            "enabled": self._forest_decor_on(),
            "detected": bool(debris or tree_objects),
            "layer": FOREST_DECOR_LAYER if debris else None,
            "forests_decorated": int(getattr(self, "forest_decor_forests", 0) or 0),
            # The plantable area of the decorated forests: the counts per ha.
            "decorated_ha": round(float(getattr(self, "forest_decor_ha", 0.0) or 0.0), 1),
            # Stumps, snags, fallen trees and bushes: Tree objects inside the
            # forests' generators, counted in their tree_count too.
            "tree_objects": tree_objects,
            # Logs and branch piles: GenericEntity in forest_decor.layer.
            "debris_count": debris,
            "by_prefab": dict(sorted((getattr(self, "forest_decor_by_prefab", None) or {}).items())),
            "placed": dict(sorted((getattr(self, "forest_decor_counts", None) or {}).items())),
            "thinning_patches": int(getattr(self, "forest_decor_patches", 0) or 0),
            "trees_cut": int(getattr(self, "forest_decor_trees_cut", 0) or 0),
            "dropped_off_ground": int(getattr(self, "forest_decor_dropped", 0) or 0),
            "debris_factor": round(float(getattr(self, "forest_decor_debris_factor", 1.0)), 4),
            "max_debris": DECOR_MAX_OBJECTS,
            "forests_failed": int(getattr(self, "forest_decor_failed", 0) or 0),
            "layer_failed": bool(getattr(self, "forest_decor_layer_failed", False)),
        }


def _is_debris_name(name: str) -> bool:
    from services.forest_decor import DEBRIS_KINDS

    return any(k.path.endswith("/" + name) for k in DEBRIS_KINDS)

