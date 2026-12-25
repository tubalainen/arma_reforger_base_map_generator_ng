"""
The project generator's side of the forest stands (config.forest_stands):
which forests are planted in stands, with what mapped ground under them, and
what that does to the object budget.

A mixin of ``EnfusionProjectGenerator``; the planting itself is
``services.forest_planter.plant_forest`` with ``services.forest_stands``.
"""

from __future__ import annotations

import logging
from typing import Optional

from config.forest_decor import DECOR_FOREST_GENERATORS
from config.forest_stands import (
    CLEARCUT_RASPBERRIES_PER_HA,
    CLEARCUT_STUMPS_PER_HA,
    FOREST_STANDS,
)
from config.forest_trees import ForestRecipe

logger = logging.getLogger(__name__)


class ForestStandPlanting:
    """Forest stands for the project generator."""

    def _reset_forest_stands(self) -> None:
        self._wooded_wetland: list = []
        self._stand_ground_index = None
        self.forest_stands_used = 0
        # #750: hectares of forest under each code of the stage grid.
        self._stage_ha = [0.0, 0.0, 0.0, 0.0]
        # #749: hectares of forest planted as each kind (config.forest_types).
        self._type_ha: dict[int, float] = {}

    def _forest_stands_on(self) -> bool:
        return bool(FOREST_STANDS)

    def _stand_origin(self) -> tuple[float, float]:
        """The terrain's south-west corner in projected metres: the stands
        are anchored to the ground, not to the map."""
        try:
            x0, y0, _, _ = self.transformer.terrain_bounds_projected
            return float(x0), float(y0)
        except Exception:  # noqa: BLE001 - no projection: anchored to the map
            return 0.0, 0.0

    def _stand_ground(self):
        """``(rock index, rock shapes, wetland index, wetland shapes)``,
        built once: the mapped bare rock and wooded wetland of the map."""
        if self._stand_ground_index is None:
            from shapely import STRtree

            def usable(shapes):
                return [g for g in shapes or () if g is not None and not g.is_empty]

            rock = usable(getattr(self, "bare_rock_polygons", None))
            wet = usable(self._wooded_wetland)
            self._stand_ground_index = (
                STRtree(rock) if rock else None, rock, STRtree(wet) if wet else None, wet,
            )
        return self._stand_ground_index

    @staticmethod
    def _stand_shape_over(index, shapes, area):
        import shapely

        if index is None:
            return None
        hits = [shapes[i] for i in index.query(area, predicate="intersects")]
        return shapely.union_all(hits) if hits else None

    def _stands_for(self, forest: dict):
        """The ``ForestStands`` of one queued forest, or None: stands are
        for the three forest generators, not for brushland and heath. The
        forest's recipe is set to its level, so that the decoration and the
        budget count the bushes and stumps it really plants."""
        area = forest.get("area")
        if (not self._forest_stands_on() or area is None or area.is_empty
                or forest.get("generator") not in DECOR_FOREST_GENERATORS):
            return None
        from services.forest_stands import ForestStands

        rock_index, rocks, wet_index, wets = self._stand_ground()
        stands = ForestStands(
            forest["recipe"], area.area / 1e4, origin=self._stand_origin(),
            rock=self._stand_shape_over(rock_index, rocks, area),
            swamp=self._stand_shape_over(wet_index, wets, area),
            stages=self.forest_stages, area=area,
            types=self.forest_types, generator=forest["generator"],
        )
        species = forest["recipe"].species
        if stands.mix is not None:
            species = stands.mix.species
            for code, share in enumerate(stands.mix.shares):
                self._type_ha[code] = self._type_ha.get(code, 0.0) + float(share) * area.area / 1e4
        forest["recipe"] = ForestRecipe(objects_per_ha=stands.objects_per_ha, species=species)
        self.forest_stands_used += 1
        if stands.stage_shares is not None:
            for code, share in enumerate(stands.stage_shares):
                self._stage_ha[code] += float(share) * area.area / 1e4
        return stands

    def _real_stage_summary(self) -> Optional[dict]:
        """#750: hectares of planted forest by real growth stage, for
        metadata.json; None on a map whose stands are the mosaic's."""
        if self.forest_stages is None or not sum(self._stage_ha):
            return None
        from services.forest_stage_source import (
            STAGE_CLEARCUT, STAGE_GROWN, STAGE_YOUNG, UNKNOWN,
        )

        return {name: round(self._stage_ha[code], 1) for name, code in (
            ("clear_felled_ha", STAGE_CLEARCUT), ("young_ha", STAGE_YOUNG),
            ("grown_ha", STAGE_GROWN), ("no_data_ha", UNKNOWN))}

    def _real_type_summary(self) -> Optional[dict]:
        """#749: hectares of planted forest by its real kind, for
        metadata.json; None on a map whose outlines decide."""
        if not self._type_ha:
            return None
        from config.forest_types import FOREST_TYPES, NO_TYPE

        names = {**{k: t.name for k, t in FOREST_TYPES.items()}, NO_TYPE: "by_outline"}
        return {f"{name}_ha": round(self._type_ha.get(k, 0.0), 1) for k, name in names.items()}

    def _forest_objects_per_ha(self, forest: dict) -> float:
        """What a queued forest wants per plantable hectare, decoration
        included (for the object budget)."""
        stands: Optional[object] = forest.get("stands")
        decor = self._decor_trees_per_ha(forest)
        if stands is None:
            return forest["recipe"].objects_per_ha + decor
        felled = 0.0
        if stands.clearcut_share and decor:
            felled = (stands.clearcut_share
                      * (CLEARCUT_STUMPS_PER_HA + CLEARCUT_RASPBERRIES_PER_HA))
        return stands.objects_per_ha * stands.mean + decor + felled
