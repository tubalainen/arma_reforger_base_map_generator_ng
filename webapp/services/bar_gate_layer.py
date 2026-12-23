"""The generator's side of the bar gates at mapped barriers (#765,
``services.bar_gates``): the plan for this map and ``bar_gates.layer``.

A mixin of ``EnfusionProjectGenerator``. Everything here is non-fatal, and a
map without a mapped barrier is exactly what it was."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

BAR_GATE_LAYER_NAME = "bar_gates.layer"


class BarGateLayer:
    """Bar gates at the mapped barriers, in the generator (#765)."""

    # Lantmäteriet's points: (lon, lat, rotation or None).
    lm_bar_gates: Optional[list] = None

    def _reset_bar_gates(self) -> None:
        self._bar_gate_plan = None           # services.bar_gates.BarGatePlan
        self._bar_gates_planned = False
        self.bar_gates_failed = False

    def _mapped_bar_gates(self) -> list:
        """Every mapped barrier, national and OSM, in terrain metres."""
        from config.bar_gates import BAR_GATE_OSM_VALUES
        from services.bar_gates import NATIONAL, OSM, Barrier

        found = [(lon, lat, NATIONAL, f"lantmateriet {n + 1}",
                  None if rotation is None else -float(rotation) % 360.0)
                 for n, (lon, lat, rotation) in enumerate(self.lm_bar_gates or [])]
        for f in (self.barrier_features or {}).get("features") or []:
            props = f.get("properties") or {}
            geom = f.get("geometry") or {}
            if props.get("barrier") in BAR_GATE_OSM_VALUES and geom.get("type") == "Point":
                lon, lat = geom["coordinates"][:2]
                found.append((lon, lat, OSM, f"osm node {props.get('osm_id')}", None))
        if not found or self.transformer is None:
            return []
        local = self.transformer.transform_points([{"x": float(b[0]), "y": float(b[1])} for b in found])
        return [Barrier(p["x"], p["z"], *b[2:]) for p, b in zip(local, found)
                if 0.0 <= p["x"] <= self.terrain_width and 0.0 <= p["z"] <= self.terrain_depth]

    def _bar_gates_for_map(self):
        """The gates, planned once per map: the barriers layer opens its
        fences for them before their own layer is written. None on a map
        without a mapped barrier, or when planning failed."""
        if self._bar_gates_planned:
            return self._bar_gate_plan
        self._bar_gates_planned = True
        try:
            barriers = self._mapped_bar_gates()
            if not barriers:
                return None
            from shapely.geometry import LineString, Point

            from config.bar_gates import BAR_GATE_POLE_CLEAR_M
            from config.roads import ROAD_KIND_PROP
            from services.bar_gates import GateRoad, plan_bar_gates

            roads = [
                GateRoad(LineString(coords), half, road.get("highway_type") or "",
                         road.get(ROAD_KIND_PROP) or "", bool(road.get("is_bridge")))
                for road, coords, half in self._written_roads() if not road.get("is_tunnel")
            ]
            keep_out = self._barrier_keep_out()
            keep_out += [Point(f["x"], f["z"]).buffer(max(float(f.get("reach_m") or 0.0), 1.0))
                         for f in self.path_fords]
            keep_out += [Point(p["coords"][0], p["coords"][2]).buffer(BAR_GATE_POLE_CLEAR_M)
                         for p in (self.power_result or {}).get("poles") or []]
            military = self._military_plan_for_map()
            self._bar_gate_plan = plan_bar_gates(
                barriers, roads, (self.terrain_width, self.terrain_depth), keep_out,
                [p for p in (military.placements if military is not None else []) if p.kind == "gate"],
            )
        except Exception:  # noqa: BLE001 - a gate must never cost the map
            logger.warning("Planning the bar gates failed", exc_info=True)
            self.bar_gates_failed = True
        return self._bar_gate_plan

    def _bar_gate_ground(self, grow_m: float) -> list:
        """The ground of every gate, grown by ``grow_m``."""
        plan = self._bar_gates_for_map()
        return [p.footprint(grow_m) for p in plan.placements] if plan is not None else []

    def _generate_bar_gates_layer(self) -> Optional[str]:
        """The gates as base-game prefabs, or None when there is none. The
        trees keep off them."""
        plan = self._bar_gates_for_map()
        if plan is None or not plan.placements:
            return None
        from config.bar_gates import BAR_GATE_TREE_CLEAR_M

        lines = [
            "// Bar gates layer: BarGate_01 (base game) across the road where a road",
            "// barrier is mapped, turned with the road (services/bar_gates.py,",
            "// config/bar_gates.py, issue #765). From the national source where there",
            "// is one (Lantmäteriet Topografi 50), and OpenStreetMap",
            "// barrier=lift_gate|swing_gate. RELATIVE_Y, written at y 0.",
        ]
        for p in plan.placements:
            lines.append(self._render_prefab_instance(
                cls=p.prefab.cls, guid=p.prefab.guid, path=p.prefab.path,
                coords=(round(p.x, 3), 0.0, round(p.z, 3)),
                inline_comment=f"bar_gate | BarGate_01 | {p.source}",
                extra_lines=[f" angles 0 {p.yaw:.2f} 0"],
            ).rstrip("\n"))
        for ground in self._bar_gate_ground(BAR_GATE_TREE_CLEAR_M):
            self._keep_clear(ground)
        return "\n".join(lines) + "\n"

    def bar_gates_block(self) -> Optional[dict]:
        """The ``bar_gates`` block of the metadata and the import manifest,
        or None on a map without a mapped barrier."""
        if self.bar_gates_failed:
            return {"detected": False, "failed": True, "placed": 0}
        plan = self._bar_gate_plan
        if plan is None:
            return None
        return {
            "detected": bool(plan.placements),
            "failed": False,
            "placed": len(plan.placements),
            "by_source": dict(plan.by_source),
            "mapped": dict(plan.mapped),
            "moved": plan.moved,
            "left_out": dict(plan.left_out),
            "layer": f"Worlds/{self.map_name}_Layers/{BAR_GATE_LAYER_NAME}",
        }
