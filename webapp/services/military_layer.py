"""The generator's side of the military areas (plan 5 C, ``services.military``):
the plan for this map, the fence runs the barriers layer lays, and
``military.layer`` (gates, guard posts, bunkers, range objects).

A mixin of ``EnfusionProjectGenerator``, which supplies ``transformer``,
``terrain_width``/``terrain_depth``, ``barrier_features``, ``_written_roads``,
``_building_boxes``, ``_keep_clear``, ``_render_prefab_instance`` and
``_namer``. Everything here is non-fatal: a failure leaves the map as it would
be without military areas, and a map without one is exactly what it was.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

MILITARY_LAYER_NAME = "military.layer"


class MilitaryLayer:
    """Military areas in the generator (plan 5 C)."""

    military_features: Optional[dict] = None

    def _reset_military(self) -> None:
        self._military_plan = None          # services.military.MilitaryPlan
        self._military_planned = False
        self._military_points: list = []
        self.military_point_stats: dict = {}
        self.military_counts: dict = {}
        self.military_failed = False

    def _has_military(self) -> bool:
        return bool((self.military_features or {}).get("features")) and self.transformer is not None

    def _military_roads(self) -> list:
        from shapely.geometry import LineString

        from services.military import Road

        out = []
        for road, coords, half in self._written_roads():
            if road.get("is_tunnel") or len(coords) < 2:
                continue
            out.append(Road(LineString(coords), half, road.get("highway_type") or "",
                            road.get("osm_id")))
        return out

    def _mapped_barriers_local(self):
        """The mapped fences, walls and hedges (``barrier_features``) as one shapely
        geometry in terrain metres, or None."""
        import shapely
        from shapely.geometry import LineString

        from config.military import MILITARY_MAPPED_BARRIER_TYPES

        lines = []
        for feature in (self.barrier_features or {}).get("features") or []:
            if (feature.get("properties") or {}).get("type") not in MILITARY_MAPPED_BARRIER_TYPES:
                continue
            geom = feature.get("geometry") or {}
            kind = geom.get("type")
            rings = ([geom.get("coordinates") or []] if kind == "LineString"
                     else geom.get("coordinates") or [] if kind in ("MultiLineString", "Polygon")
                     else [])
            for ring in rings:
                if len(ring) < 2:
                    continue
                pts = self.transformer.transform_points(
                    [{"x": float(c[0]), "y": float(c[1])} for c in ring])
                lines.append(LineString([(p["x"], p["z"]) for p in pts]))
        return shapely.union_all(lines) if lines else None

    def _military_taken(self):
        """Ground a guard post or a bunker may not stand on: the placed
        buildings' boxes and the clear ground written so far (water,
        railways)."""
        import shapely
        from shapely.geometry import Polygon

        parts = [Polygon(r) for r in self._building_boxes if len(r) >= 3]
        parts += [g for g in getattr(self, "_water_ground", []) or [] if g is not None]
        return shapely.union_all(parts) if parts else None

    def _military_plan_for_map(self):
        """The bases' fences, gates and guard posts, planned once per map
        (the barriers layer and military.layer share it). None when the map
        has no base or planning failed."""
        if self._military_planned:
            return self._military_plan
        self._military_planned = True
        if not self._has_military():
            return None
        try:
            from services.military import plan_military

            self._military_plan = plan_military(
                self.military_features, self.transformer, self._military_roads(),
                mapped=self._mapped_barriers_local(), taken=self._military_taken(),
            )
        except Exception:  # noqa: BLE001 - a base must never cost the map
            logger.warning("Planning the military areas failed", exc_info=True)
            self._military_plan = None
            self.military_failed = True
        return self._military_plan

    def _military_fences(self) -> list:
        """``plan_barriers(extra=...)`` entries for the bases' perimeters."""
        from config.barriers import FAMILIES

        plan = self._military_plan_for_map()
        if plan is None:
            return []
        return [
            (fence.line, "military_fence", FAMILIES.get(fence.family), f"military {fence.key}")
            for fence in plan.fences if FAMILIES.get(fence.family) is not None
        ]

    def _generate_military_layer(self) -> Optional[str]:
        """Gates, guard posts, bunkers and firing-range objects, or None when
        nothing is placed. Written after the buildings and barriers; the
        trees keep off what it places."""
        self.military_counts = {}
        if not self._has_military():
            return None
        try:
            import shapely

            from services.military import plan_points

            plan = self._military_plan_for_map()
            placements = list(plan.placements) if plan is not None else []
            taken = self._military_taken()
            # A bunker or a range post keeps off the roads and off the gates.
            roads = self._military_roads()
            road_ground = [r.line.buffer(r.half + 1.0) for r in roads]
            parts = ([taken] if taken is not None else []) + road_ground + [
                p.footprint(1.0) for p in placements]
            points, stats = plan_points(
                self.military_features, self.transformer,
                (self.terrain_width, self.terrain_depth), roads,
                taken=shapely.union_all(parts) if parts else None,
            )
            self.military_point_stats = stats
            placements += points
        except Exception:  # noqa: BLE001
            logger.warning("Military objects were not placed", exc_info=True)
            self.military_failed = True
            return None
        if not placements:
            return None
        lines = [
            "// Military layer: the gate and guard post where the main road enters a",
            "// military area, bunkers and firing-range buildings from OpenStreetMap",
            "// (landuse=military, military=bunker|range), as base-game prefabs",
            "// (services/military.py, config/military.py, plan 5 C). The fences",
            "// round the areas are in barriers.layer.",
        ]
        for place in placements:
            p = place.prefab
            label = p.path.rsplit("/", 1)[-1].removesuffix(".et")
            self.military_counts[label] = self.military_counts.get(label, 0) + 1
            # RELATIVE_Y prefabs stand on the ground at y 0 (all measured so).
            lines.append(self._render_prefab_instance(
                cls=p.cls, guid=p.guid, path=p.path,
                coords=(round(place.x, 3), 0.0, round(place.z, 3)),
                inline_comment=f"{place.kind} | {label} | {place.source}",
                extra_lines=[f" angles 0 {place.yaw:.2f} 0"] if place.yaw else None,
            ).rstrip("\n"))
            try:
                self._keep_clear(place.footprint(1.0))
            except Exception:  # noqa: BLE001
                logger.warning("Could not keep the trees off a military object", exc_info=True)
        return "\n".join(lines) + "\n"

    def military_block(self) -> Optional[dict]:
        """The ``military`` block of the metadata and the import manifest, or
        None on a map without a military area (its metadata stays as it
        was)."""
        if not self._has_military():
            return None
        plan = self._military_plan
        counts = plan.counts() if plan is not None else {}
        return {
            "failed": bool(self.military_failed),
            "bases": int(counts.get("bases", 0)),
            "fenced": int(counts.get("fenced", 0)),
            "too_large_to_fence": int(counts.get("too_large", 0)),
            "fence_runs": int(counts.get("fence_runs", 0)),
            "fence_families": dict(counts.get("families") or {}),
            "placed": dict(self.military_counts),
            "skipped": {k: int(v) for k, v in {
                **{k: v for k, v in (plan.stats if plan is not None else {}).items()},
                **self.military_point_stats,
            }.items() if v and k not in ("bunker_points", "bunker_ways", "ranges")},
            "layer": f"Worlds/{self.map_name}_Layers/{MILITARY_LAYER_NAME}",
        }
