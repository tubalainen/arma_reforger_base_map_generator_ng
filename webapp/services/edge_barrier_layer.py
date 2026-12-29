"""The generator's side of the barriers where roads leave the map (#893,
``services.edge_barriers``): the plan for this map and
``edge_barriers.layer``.

A mixin of ``EnfusionProjectGenerator``. Everything here is non-fatal, and a
map no road leaves is exactly what it was."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

EDGE_BARRIER_LAYER_NAME = "edge_barriers.layer"


class EdgeBarrierLayer:
    """Cliffs across the roads that leave the map, in the generator (#893)."""

    # features.edge_barriers (services.map_generator.edge_barriers_requested).
    edge_barriers: bool = True

    def _reset_edge_barriers(self) -> None:
        self._edge_barrier_plan = None        # services.edge_barriers.EdgeBarrierPlan
        self._edge_barriers_planned = False
        self._edge_barrier_heights: list = []  # coords Y per piece, None: no ground
        self.edge_barriers_failed = False
        self.edge_barriers_written = 0

    def _edge_barriers_for_map(self):
        """The barriers, planned once per map: the fences, the lamps and the
        edge posts keep off them before and after their own layer is written.
        None when the feature is off, no road leaves the map, or planning
        failed."""
        if self._edge_barriers_planned:
            return self._edge_barrier_plan
        self._edge_barriers_planned = True
        if not self.edge_barriers:
            return None
        try:
            roads = (self.road_data or {}).get("roads") or []
            if not any(road.get("edge_exits") for road in roads):
                return None
            import zlib

            from config.edge_barriers import EDGE_BARRIER_PIECES
            from services.edge_barriers import plan_edge_barriers

            self._edge_barrier_plan = plan_edge_barriers(
                roads, (self.terrain_width, self.terrain_depth), EDGE_BARRIER_PIECES,
                keep_out=self._barrier_keep_out(),
                seed=zlib.crc32(f"edge_barriers|{self.map_name}".encode("utf-8")),
            )
        except Exception:  # noqa: BLE001 - a barrier must never cost the map
            logger.warning("Planning the map-edge barriers failed", exc_info=True)
            self.edge_barriers_failed = True
        return self._edge_barrier_plan

    def _edge_barrier_ground(self, grow_m: float) -> list:
        """The ground of every piece, grown by ``grow_m``."""
        plan = self._edge_barriers_for_map()
        return [p.footprint(grow_m) for p in plan.pieces] if plan is not None else []

    def _edge_barrier_lowest_ground(self, piece, heights) -> Optional[float]:
        """The lowest ground under a piece's box, so that no end of it hangs
        over a slope; None where the ground is not known."""
        import numpy as np

        from config.edge_barriers import EDGE_BARRIER_GROUND_STEP_M

        min_x, min_z, max_x, max_z = piece.footprint().bounds
        nx = max(2, int((max_x - min_x) / EDGE_BARRIER_GROUND_STEP_M) + 2)
        nz = max(2, int((max_z - min_z) / EDGE_BARRIER_GROUND_STEP_M) + 2)
        # The box's own bounds are sampled, not the turned box: a little more
        # ground than the piece stands on, which can only set it lower.
        xs, zs = np.meshgrid(np.linspace(min_x, max_x, nx), np.linspace(min_z, max_z, nz))
        ground = np.asarray(heights.at(xs.ravel(), zs.ravel()), dtype=float)
        ground = ground[np.isfinite(ground)]
        return float(ground.min()) if ground.size else None

    def _generate_edge_barriers_layer(self) -> Optional[str]:
        """The pieces as base-game prefabs, or None when there is none. The
        trees, shrubs and stones keep off them."""
        plan = self._edge_barriers_for_map()
        if plan is None or not plan.pieces:
            return None
        from config.edge_barriers import EDGE_BARRIER_TREE_CLEAR_M

        heights, _reason = self._built_ground()
        if heights is None:
            # The pieces are not RELATIVE_Y: without the ground there is no
            # height to write them at.
            plan.stats["no_ground"] = len(plan.pieces)
            return None

        lines = [
            "// Map-edge barriers layer: granite cliffs (base game) across every road",
            "// that leaves the map, so a vehicle cannot follow the road off the",
            "// terrain (services/edge_barriers.py, config/edge_barriers.py, issue",
            "// #893). A run lies along the terrain's edge where the road crosses it,",
            "// and across the road where it stops short of the edge. Not RELATIVE_Y:",
            "// coords Y is the lowest ground under the piece.",
        ]
        written = 0
        no_ground = 0
        for piece in plan.pieces:
            ground = self._edge_barrier_lowest_ground(piece, heights)
            if ground is None:
                no_ground += 1
                continue
            run = plan.runs[piece.run]
            y = 0.0 if piece.prefab.relative_y else ground
            if piece.prefab.relative_y:
                at_origin = float(heights.at([piece.x], [piece.z])[0])
                y = ground - at_origin if at_origin == at_origin else 0.0
            where = f"{run.edge} edge" if run.edge else "road end"
            ways = ", ".join(str(e.osm_id) for e in run.exits if e.osm_id is not None)
            lines.append(self._render_prefab_instance(
                cls=piece.prefab.cls, guid=piece.prefab.guid, path=piece.prefab.path,
                coords=(round(piece.x, 3), round(y, 3), round(piece.z, 3)),
                inline_comment=(f"edge_barrier | {piece.prefab.key} | run {piece.run + 1}"
                                f" | {where}" + (f" | osm way {ways}" if ways else "")),
                extra_lines=[f" angles 0 {piece.yaw:.2f} 0"],
            ).rstrip("\n"))
            self._keep_clear(piece.footprint(EDGE_BARRIER_TREE_CLEAR_M))
            written += 1
        if no_ground:
            plan.stats["no_ground"] = no_ground
        self.edge_barriers_written = written
        if not written:
            return None
        return "\n".join(lines) + "\n"

    def edge_barriers_block(self) -> Optional[dict]:
        """The ``edge_barriers`` block of the metadata and the import
        manifest, or None on a map no road leaves (or with the feature off)."""
        if self.edge_barriers_failed:
            return {"detected": False, "failed": True, "pieces": 0}
        plan = self._edge_barrier_plan
        if plan is None:
            return None
        stats = plan.stats
        block = {
            "detected": bool(self.edge_barriers_written),
            "failed": False,
            "pieces": self.edge_barriers_written,
            "runs": stats.get("runs", 0),
            "at_edge": stats.get("at_edge", 0),
            "at_road_end": stats.get("at_road_end", 0),
            "roads": stats.get("exits", 0),
            "length_m": stats.get("length_m", 0.0),
            "by_class": dict(stats.get("by_class") or {}),
            "by_piece": dict(stats.get("by_piece") or {}),
            "left_out": dict(stats.get("skipped_by") or {}),
        }
        if stats.get("no_ground"):
            block["left_out"]["no_ground"] = stats["no_ground"]
        if stats.get("kept_on_the_road"):
            # On the road itself, so kept although a building, water or a
            # rail bed is under the piece (services.edge_barriers).
            block["kept_on_the_road"] = stats["kept_on_the_road"]
        if self.edge_barriers_written:
            block["layer"] = f"Worlds/{self.map_name}_Layers/{EDGE_BARRIER_LAYER_NAME}"
        return block
