"""
The project generator's side of the power-line corridors (#636): what the
corridor planting needs from the map, and writing what it planted. Mixed
into ``EnfusionProjectGenerator``; the placement itself is
``services.power_corridors``.
"""

from __future__ import annotations

import logging

import numpy as np

from config.power_corridors import (
    CORRIDOR_FOREST_GENERATORS, CORRIDOR_SPECIES, POLE_FOOT_CLEAR_M,
    POWER_CORRIDOR_DRESSING_ENABLED,
)

logger = logging.getLogger(__name__)


class PowerCorridorPlanting:
    """Mixed into ``EnfusionProjectGenerator``."""

    power_corridor_stats: dict

    def _corridor_dressing_wanted(self) -> bool:
        return bool(
            POWER_CORRIDOR_DRESSING_ENABLED
            and getattr(self, "plant_trees", True)
            and getattr(self, "dress_power_corridors", True)
            and (getattr(self, "power_result", None) or {}).get("corridor_lines")
        )

    def _corridor_lines(self) -> list:
        """The planned lines as ``power_corridors.CorridorLine``."""
        from config.power_lines import FAMILIES
        from services.power_corridors import CorridorLine

        out = []
        for line, half, key in (getattr(self, "power_result", None) or {}).get("corridor_lines") or []:
            fam = FAMILIES.get(key)
            if fam is None or half <= 0:
                continue
            prefabs = [p for p in (fam.pole, fam.end_pole) if p is not None]
            reach = max(abs(slot[0]) for p in prefabs for slot in p.slots)
            out.append(CorridorLine(line, float(half), key, fam.min_clearance_m, reach))
        return out

    def _corridor_pole_feet(self) -> list:
        """``(x, z, keep_out)`` per pole: its measured footprint as it
        stands, grown by ``POLE_FOOT_CLEAR_M``. A station's ground is clear
        ground of its own already."""
        from services.power_lines import _footprint

        out = []
        for pole in (getattr(self, "power_result", None) or {}).get("poles") or []:
            if pole.get("station"):
                continue
            try:
                x, _, z = pole["coords"]
                out.append((float(x), float(z),
                            _footprint(pole["prefab"], x, z, pole["yaw"], POLE_FOOT_CLEAR_M)))
            except Exception:  # noqa: BLE001 - one odd pole must not cost the rest
                continue
        return out

    def _corridor_forests(self, pending) -> list:
        """``(outline, generator)`` of every planted forest, uncut."""
        import shapely
        from shapely.geometry import Polygon

        out = []
        for forest in pending or []:
            if forest.get("generator") not in CORRIDOR_FOREST_GENERATORS:
                continue
            try:
                poly = Polygon(forest["ring"], [h for h in forest["holes"] if len(h) >= 4])
                if not poly.is_valid:
                    poly = shapely.make_valid(poly)
                if not poly.is_empty:
                    out.append((poly, forest["generator"]))
            except Exception:  # noqa: BLE001
                continue
        return out

    def _plant_power_corridors(self, pending, heights, terrain, clear, water_beds):
        """Bushes, young trees, tufts and stumps where a power line's
        corridor crosses a planted forest (#636). Returns one
        ``PlantedForest`` whose kinds index ``CORRIDOR_SPECIES``; written by
        ``_write_power_corridors``. Open ground under a line gets nothing."""
        from services.forest_planter import _EMPTY

        self.power_corridor_stats = {}
        if not self._corridor_dressing_wanted() or not pending:
            return _EMPTY
        try:
            import shapely

            from services.power_corridors import plant_corridors
            from services.shrub_lines import Ground

            base = getattr(self, "_shrub_forest_ground", (None, None))[0]
            if base is None:
                self._shrub_line_ground(pending, clear, water_beds, terrain)
                base = self._shrub_forest_ground[0]
            # The corridor is clear ground of the trees: its own plants keep
            # off everything else that is (roads, water, buildings, a
            # station's yard), not off the cut itself.
            cuts = getattr(self, "_power_line_cut_ids", set())
            shapes = [g for g in base.clear if id(g) not in cuts]
            ground = Ground(
                clear=shapes, clear_tree=shapely.STRtree(shapes) if shapes else None,
                closed=base.closed, closed_tree=base.closed_tree,
                keep_off=water_beds, terrain=terrain.bounds if terrain is not None else None,
            )
            planted, stats = plant_corridors(
                self._corridor_lines(), self._corridor_forests(pending),
                self._corridor_pole_feet(), heights, salt=self.map_name, ground=ground,
            )
        except Exception:  # noqa: BLE001 - the dressing must never cost the map
            logger.warning("Power-line corridors were not planted", exc_info=True)
            return _EMPTY
        self.power_corridor_stats = stats
        return planted

    def _write_power_corridors(self, planted, stands) -> int:
        """Drop what stands on a stone or too near a planted tree (the
        forest's own, at the cut's side), then write the rest as top-level
        trees in their own block (y 0, as #480's). Returns how many."""
        if not len(planted):
            return 0
        from services.enfusion_project_generator import _subset_planted

        planted = self._keep_trees_off_stones(planted)
        keep = np.ones(len(planted), dtype=bool)
        if stands:
            from scipy.spatial import cKDTree

            from config.forest_trees import TREE_MIN_SPACING_M

            trees = np.concatenate(stands)
            if trees.size:
                near = cKDTree(trees).query(
                    np.column_stack([planted.x, planted.z]), k=1,
                    distance_upper_bound=TREE_MIN_SPACING_M,
                )[0]
                keep = ~np.isfinite(near)
        plants = _subset_planted(planted, keep)
        self.power_corridor_stats = {**(self.power_corridor_stats or {}), "written": len(plants)}
        if not len(plants):
            return 0
        self._extras_text += (
            "\n// Power-line corridors through forest (#636): bushes, young trees,\n"
            "// grass tufts and stumps under the wires, only inside the forest\n"
            "// outlines. No young tree past growth stage 1; stage 0 under the wires.\n"
            + self._single_tree_blocks(plants, CORRIDOR_SPECIES) + "\n"
        )
        return len(plants)

    def _stone_clear_ground(self, land: dict) -> list:
        """The clear ground as the stones see it (#636). A corridor through
        forest was never meant to lose its stones with its trees: the part
        of each line's cut inside a forest outline is open to them again,
        but for the poles' feet. Outside the forests the cut stays what it
        was, so open ground is unchanged."""
        clear = list(self._clear_ground)
        cuts = getattr(self, "_power_line_cut_ids", set())
        if not cuts or not self._corridor_dressing_wanted():
            return clear
        try:
            from shapely.ops import unary_union

            forest = [g for key, shapes in (land or {}).items() if key.startswith("forest_")
                      for g in shapes if g is not None and not g.is_empty]
            if not forest:
                return clear
            woods = unary_union(forest)
            out = []
            for g in clear:
                if id(g) not in cuts:
                    out.append(g)
                    continue
                rest = g.difference(woods)
                if not rest.is_empty:
                    out.append(rest)
            feet = [foot for x, z, foot in self._corridor_pole_feet() if foot.intersects(woods)]
            return out + feet
        except Exception:  # noqa: BLE001 - the stones then keep off the cut, as before
            logger.warning("Could not open the power-line corridors to the stones", exc_info=True)
            return clear
