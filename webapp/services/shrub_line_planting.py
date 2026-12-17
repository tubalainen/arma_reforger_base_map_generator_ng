"""
The project generator's side of the shrub lines (#480): gathers the edges and
the ground to keep off from what the layers wrote, plants them with
``services.shrub_lines``, and writes them after the forests.

A mixin of ``EnfusionProjectGenerator``, kept in its own file so that the
generator carries only the two calls. Every failure is non-fatal: a map
without its shrub lines is still a map.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config.shrub_lines import (
    NO_LINE_HIGHWAYS,
    POLE_RADIUS_M,
    POLE_SHRUBS_PER_POLE,
    FIELD_STRIP_LINES_ENABLED,
    FIELD_STRIP_PROFILE,
    OPEN_EDGE_DENSITY_FACTOR,
    FOREST_ROAD_DITCH_EXACT,
    FOREST_ROAD_LINES_ENABLED,
    FOREST_ROAD_PROFILE,
    FOREST_ROAD_SPECIES,
    FOREST_TRAIL_PROFILE,
    FOREST_TRAIL_SPECIES,
    planted_profile,
    POND_LINES_ENABLED,
    POND_MAX_AREA_M2,
    POND_BED_SEARCH_M,
    POND_PROFILE,
    POND_SPECIES,
    RAIL_LINES_ENABLED,
    RAIL_PROFILE,
    RAIL_SLOPE_MAX_DEG,
    ROAD_DITCH_SEARCH_M,
    ROAD_PROFILE,
    ROAD_SPECIES,
    SHRUB_LINE_SEED,
    SHRUB_LINES_ENABLED,
    TRAIL_PREFAB_MARK,
    TRAIL_PROFILE,
    scaled,
)

from config.river_banks import (
    RIVER_BANK_CROP_FREE_M,
    RIVER_BANK_OPEN_LAND_USE,
    RIVER_BANK_PROFILE,
    RIVER_BANK_SPECIES,
    RIVER_BANKS_ENABLED,
    RIVER_FOREST_BANK_PROFILE,
    RIVER_REED_IN_WATER_M,
    RIVER_REED_PROFILE,
    RIVER_REED_SPECIES,
)

logger = logging.getLogger(__name__)

# Clear ground round what the lines must leave open, beyond what the clear
# ground of the map already holds.
CULVERT_CLEAR_M = 4.0          # round each pipe end of a ditch entrance or a stream crossing
DECK_END_CLEAR_M = 8.0         # past each end of a bridge deck (its abutment and ramp)
BUILDING_SURROUND_M = 15.0     # round a building's box: its garden (#466) or yard ring (#479, 15 m from the walls)
# A field or forest entrance across the ditch (#334) stays open: a corridor
# from the road out past the line's reach, the crossing's width and a metre
# or two either side, so no shrub stands in the way into the field.
ENTRANCE_GAP_HALF_M = 5.0
ENTRANCE_GAP_REACH_M = 22.0

# Land use that is forest: open to the forest band (#487), though the
# #392 list closes it to everything else.
FOREST_LAND_USE = ("forest", "wood")

# One species table for every line, so a planted object's kind indexes it.
SHRUB_LINE_SPECIES = tuple(
    {k.guid: k for k in ROAD_SPECIES + POND_SPECIES + FOREST_ROAD_SPECIES
     + FOREST_TRAIL_SPECIES}.values()
)
# #600: the reeds and bank plants along rivers, the kinds not yet in it.
SHRUB_LINE_SPECIES = SHRUB_LINE_SPECIES + tuple(
    {k.guid: k for k in RIVER_REED_SPECIES + RIVER_BANK_SPECIES
     if k.guid not in {s.guid for s in SHRUB_LINE_SPECIES}}.values()
)
# Along a ditch between two crop fields (#488): the road kinds of the genera
# vanilla's field-boundary bushes are.
def _field_ditch_species():
    from config.field_ditches import FIELD_DITCH_SHRUB_GENERA

    return tuple(k for k in ROAD_SPECIES if any(g in k.path for g in FIELD_DITCH_SHRUB_GENERA))


FIELD_DITCH_SPECIES = _field_ditch_species()
# Under the wires at a pole's foot: bushes only, no young tree.
POLE_SPECIES = tuple(k for k in ROAD_SPECIES if "/Trees/" not in k.path)


def _remap(planted, species):
    """``planted.kind`` indexes ``species``; make it index SHRUB_LINE_SPECIES."""
    from services.forest_planter import PlantedForest

    if not len(planted):
        return planted
    at = {k.guid: i for i, k in enumerate(SHRUB_LINE_SPECIES)}
    table = np.array([at[k.guid] for k in species])
    return PlantedForest(
        kind=table[planted.kind], x=planted.x, y=planted.y, z=planted.z,
        pitch=planted.pitch, yaw=planted.yaw, roll=planted.roll, scale=planted.scale,
    )


class ShrubLinePlanting:
    """Mixed into ``EnfusionProjectGenerator``."""

    shrub_line_counts: dict

    def _shrub_lines_wanted(self) -> bool:
        """Whether the map has an edge a shrub line grows along (#480)."""
        if (not SHRUB_LINES_ENABLED or not getattr(self, "plant_trees", True)
                or not getattr(self, "plant_shrub_lines", True)):
            return False
        return bool(
            getattr(self, "_road_lines_written", None)
            or (getattr(self, "rail_features", None) or {}).get("features")
            or (getattr(self, "power_result", None) or {}).get("poles")
            or (POND_LINES_ENABLED and (getattr(self, "water_features", None) or {}).get("features"))
            or getattr(self, "field_ditch_lines", None)
            or (RIVER_BANKS_ENABLED and getattr(self, "river_stretches", None))
        )

    # --- what the lines grow along -------------------------------------

    def _shrub_road_edges(self):
        from services.shrub_lines import Edge

        roads, trails = [], []
        for road, points in getattr(self, "_road_lines_written", []) or []:
            if road.get("is_bridge") or road.get("is_tunnel") or road.get("paint_only"):
                continue
            if (road.get("highway_type") or "") in NO_LINE_HIGHWAYS:
                continue
            if len(points) < 2:
                continue
            width = max(float(road.get("width_m") or 4.0), float(road.get("built_width_m") or 0.0))
            edge = Edge(np.asarray(points), start_m=width / 2.0,
                        key=str(road.get("osm_id") or len(roads) + len(trails)))
            prefab = road.get("enfusion_prefab") or ""
            (trails if TRAIL_PREFAB_MARK in prefab else roads).append(edge)
        return roads, trails

    def _shrub_rail_edges(self):
        from services.shrub_lines import Edge

        if not RAIL_LINES_ENABLED or not (self.rail_features or {}).get("features"):
            return []
        from services.railways import keep_clear_lines

        out = []
        for line, reach in keep_clear_lines(self.rail_features, self.transformer):
            for part in getattr(line, "geoms", [line]):
                coords = np.asarray(part.coords)[:, :2]
                if len(coords) >= 2:
                    out.append(Edge(coords, start_m=float(reach), key=f"rail{len(out)}"))
        return out

    def _rail_structure_ends(self) -> list:
        """Both ends of every railway bridge and tunnel, ``(x, z, reach)``:
        the abutment or the portal stays clear like a road deck's end."""
        if not (getattr(self, "rail_features", None) or {}).get("features"):
            return []
        from config.railways import RAIL_CLEARANCE_LINE_M
        from services.railways import _features, _local_line, is_structure

        out = []
        for feature in _features(self.rail_features):
            if not is_structure(feature.get("properties") or {}):
                continue
            try:
                line = _local_line(feature, self.transformer)
            except Exception:  # noqa: BLE001
                continue
            for part in getattr(line, "geoms", [line]) if line is not None else []:
                coords = np.asarray(part.coords)
                if len(coords) >= 2:
                    for end in (coords[0], coords[-1]):
                        out.append((float(end[0]), float(end[1]), RAIL_CLEARANCE_LINE_M))
        return out

    def _shrub_pond_edges(self):
        import shapely
        from shapely.geometry import Polygon, shape

        from services.heightmap_generator import STANDING_WATER_TAGS
        from services.shrub_lines import Edge, outside_sides
        from services.utils.rasterize import feature_matches_tags

        if not POND_LINES_ENABLED or not self.water_features or POND_MAX_AREA_M2 <= 0:
            return []
        polys = []
        for feature in self.water_features.get("features", []) or []:
            geometry = feature.get("geometry") or {}
            if geometry.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            if not feature_matches_tags(feature, STANDING_WATER_TAGS):
                continue
            try:
                local = self._local_polygon(shape(geometry))
            except Exception:  # noqa: BLE001 - one bad pond must not cost the rest
                continue
            if local is not None and not local.is_empty:
                polys.append(shapely.make_valid(local))
        if not polys:
            return []
        # One pond drawn twice (a lake and a reservoir over it, OSM and the
        # national map) is one shore.
        merged = shapely.union_all(polys)
        out = []
        for poly in getattr(merged, "geoms", [merged]):
            if not isinstance(poly, Polygon) or not 0 < poly.area <= POND_MAX_AREA_M2:
                continue
            ring = np.asarray(poly.exterior.coords)[:, :2]
            out.append(Edge(ring, start_m=0.0, sides=outside_sides(ring), key=f"pond{len(out)}"))
        return out

    def _shrub_river_edges(self) -> list:
        """One edge per wet stretch of a stream, river or canal (#600): the
        water's centre line, ``start_m`` the water's edge (half its width; the
        median width of a river spread across its area). Both sides."""
        from services.shrub_lines import Edge

        if not RIVER_BANKS_ENABLED:
            return []
        out = []
        for stretch in getattr(self, "river_stretches", None) or []:
            points = getattr(stretch, "points", None) or []
            if len(points) < 2:
                continue
            coords = np.array([(float(p[0]), float(p[2])) for p in points], dtype=np.float64)
            out.append(Edge(coords, start_m=float(stretch.width_m) / 2.0, key=f"river{len(out)}"))
        return out

    def _river_bank_strip(self, rivers):
        """The ground beside the water that no crop field holds (#600): the
        bed's margin and RIVER_BANK_CROP_FREE_M beyond, as the masks paint it."""
        import shapely
        from shapely.geometry import LineString

        from config.rivers import RIVER_BED_MARGIN_M

        if not rivers:
            return None
        return shapely.union_all([
            LineString(e.coords).buffer(e.start_m + RIVER_BED_MARGIN_M + RIVER_BANK_CROP_FREE_M)
            for e in rivers
        ])

    def _field_ditch_edges(self) -> list:
        """One edge per ditch between two crop fields (#488): its centre line,
        ``start_m`` the ditch's top (the road ditch's profile, #332), so the
        line stands on the grass verge beside it, never in the ditch."""
        from config.field_ditches import FIELD_DITCH_SHRUBS_ENABLED
        from config.roads import ROAD_DITCH_BOTTOM_M, ROAD_DITCH_OUTER_M
        from services.shrub_lines import Edge

        if not FIELD_DITCH_SHRUBS_ENABLED:
            return []
        top = ROAD_DITCH_BOTTOM_M / 2.0 + ROAD_DITCH_OUTER_M
        out = []
        for line in getattr(self, "field_ditch_lines", None) or []:
            for part in getattr(line, "geoms", [line]):
                coords = np.asarray(part.coords, dtype=np.float64)[:, :2]
                if len(coords) >= 2:
                    out.append(Edge(coords, start_m=top, key=f"fieldditch{len(out)}"))
        return out

    # --- what they keep off ---------------------------------------------

    def _mown_grass_local(self) -> list:
        """Grass parcels that are cut for hay or silage (ley): no bush grows
        in them, so a road's line stops at the parcel's edge. Pasture,
        meadow and fallow stay open."""
        from shapely.geometry import shape

        from config.shrub_lines import MOWN_GRASS_GROUPS

        out = []
        for feature in (getattr(self, "field_features", None) or {}).get("features", []) or []:
            props = feature.get("properties") or {}
            if props.get("crop_group") not in MOWN_GRASS_GROUPS:
                continue
            if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
                continue
            try:
                local = self._local_polygon(shape(feature["geometry"]))
            except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
                continue
            if local is not None and not local.is_empty:
                out.append(local)
        return out

    def _field_strip_edges(self) -> list:
        """One edge per road for the #430 strip's line: the road's centre
        line, ``start_m`` its half width and its bed. Where a ditch lies
        beyond (read per station by the planter), the strip starts past it
        (``road_margin_width_m``)."""
        from config.roads import ROAD_BED_MARGIN_M
        from services.shrub_lines import Edge

        out = []
        for road, points in getattr(self, "_road_lines_written", []) or []:
            if road.get("is_bridge") or road.get("is_tunnel") or road.get("paint_only"):
                continue
            if (road.get("highway_type") or "") in NO_LINE_HIGHWAYS or len(points) < 2:
                continue
            half = max(float(road.get("width_m") or 4.0), float(road.get("built_width_m") or 0.0)) / 2.0
            out.append(Edge(np.asarray(points, dtype=np.float64), start_m=half + ROAD_BED_MARGIN_M,
                            key=f"strip{road.get('osm_id') or len(out)}"))
        return out

    def _shrub_line_ground(self, pending, clear, water_beds, terrain):
        import shapely
        from shapely.geometry import LineString, Point, Polygon

        from config.forest_trees import EDGE_BAND_WIDTH_M, EDGE_FOREST_GENERATORS
        from services.shrub_lines import Ground

        extra = []
        for x, z in getattr(self, "_culvert_xz", []) or []:
            extra.append(Point(x, z).buffer(CULVERT_CLEAR_M))
        for plan in getattr(self, "road_bridges", []) or []:
            if getattr(plan, "height_a", None) is None:
                continue
            for end in (plan.joints[0], plan.joints[-1]):
                extra.append(Point(end[0], end[-1]).buffer(plan.half_width_m + DECK_END_CLEAR_M))
        for x, z, reach in self._rail_structure_ends():
            extra.append(Point(x, z).buffer(reach + DECK_END_CLEAR_M))
        for entrance in getattr(self, "ditch_entrances", []) or []:
            try:
                ax, az = entrance["along"]
                side = entrance["side"]
                nx, nz = -az * side, ax * side       # culverts.py's left
                x, z = float(entrance["x"]), float(entrance["z"])
                reach = float(entrance.get("bottom_m") or 0.0) + ENTRANCE_GAP_REACH_M
                extra.append(LineString([(x, z), (x + nx * reach, z + nz * reach)])
                             .buffer(ENTRANCE_GAP_HALF_M, cap_style="flat"))
            except Exception:  # noqa: BLE001 - one odd record must not cost the rest
                continue
        corridors = getattr(self, "_power_corridor_ids", set())
        lines_clear = list(clear) + extra
        # A pole's foot is inside its own line's corridor: the bushes there
        # keep off everything else.
        poles_clear = [g for g in clear if id(g) not in corridors] + extra

        closed = []
        woods = []          # planted forests (#487), raw outlines
        scrub = []          # every other forest outline
        for forest in pending or []:
            try:
                poly = Polygon(forest["ring"], [h for h in forest["holes"] if len(h) >= 4])
                if not poly.is_valid:
                    poly = shapely.make_valid(poly)
                # The #392 band in front of a planted forest is that forest's.
                grow = EDGE_BAND_WIDTH_M if forest.get("generator") in EDGE_FOREST_GENERATORS else 0.0
                closed.append(poly.buffer(grow) if grow else poly)
                (woods if grow else scrub).append(poly)
            except Exception:  # noqa: BLE001
                continue
        n_forest = len(closed)
        closed += self._edge_closed_land()
        n_land = len(closed)
        crops = []
        try:
            crops = [c for c in self._crop_fields_local() if c is not None and not c.is_empty]
        except Exception:  # noqa: BLE001 - the lines just grow into the fields
            logger.warning("Could not read the fields for the shrub lines", exc_info=True)

        for ring in getattr(self, "_building_boxes", []) or []:
            if len(ring) >= 3:
                closed.append(Polygon(ring).buffer(BUILDING_SURROUND_M))
        # #487: the band inside a planted forest along its roads. Its ground
        # is the open line's, but the planted forests are open to it (scrub
        # and heath stay closed: shrubland already); the caller keeps only
        # what stands inside a planted forest, not its #392 band outside.
        # Forest or wood mapped as land use is the band's own ground; the
        # rest of that list (towns, yards, scrub...) stays closed to it.
        not_forest = (scrub + self._edge_closed_land(skip=FOREST_LAND_USE)
                      + closed[n_land:])
        # #600: a stream through a village keeps its reeds and bank plants:
        # the town's outline is open to them, its houses and yards are not.
        river_closed = (closed[:n_forest] + self._edge_closed_land(skip=RIVER_BANK_OPEN_LAND_USE)
                        + closed[n_land:])
        river_closed = [g for g in river_closed if g is not None and not g.is_empty]
        closed = [g for g in closed if g is not None and not g.is_empty]
        not_forest = [g for g in not_forest if g is not None and not g.is_empty]
        no_crops = list(closed)
        closed += crops
        # A ley is mown up to the road, not into the pond's wet margin.
        mown = [g for g in self._mown_grass_local() if g is not None and not g.is_empty]

        bounds = terrain.bounds if terrain is not None else None

        def ground(shapes, closed):
            return Ground(
                clear=shapes, clear_tree=shapely.STRtree(shapes) if shapes else None,
                closed=closed, closed_tree=shapely.STRtree(closed) if closed else None,
                keep_off=water_beds, terrain=bounds,
            )
        # The #430 strip's line (owner 2026-12-14): all but the crop closed;
        # it stands only beside a crop field, which the caller checks.
        self._shrub_strip_ground = (ground(lines_clear, no_crops + mown),
                                    shapely.union_all(crops) if crops else None)
        woods = [g for g in woods if g is not None and not g.is_empty]
        self._shrub_forest_ground = (ground(lines_clear, not_forest + crops + mown),
                                     shapely.union_all(woods) if woods else None)
        # #488: the hedgerow beside a ditch between two fields. Its 3 m verge
        # is crop-free in the surface masks and unmown (a ley's too), though
        # inside both fields' outlines: everything but the crop and the ley
        # stays closed. It keeps off water and the road ditches, not its own
        # ditch: the line starts at that ditch's top, and the planter's mask
        # reaches a cell past what it flags.
        import dataclasses
        self._shrub_ditch_ground = dataclasses.replace(
            ground(lines_clear, no_crops), keep_off=self._field_ditch_keep_off(water_beds))
        # #600: the bank of a stream or river. A crop field is closed but for
        # the strip along the water the masks keep free of crop; the reeds
        # stand at the water's edge, in the clear ground the water keeps for
        # the forests (the stream's own), but not in a lake or a road ditch.
        self._shrub_river_ground = None
        rivers = self._shrub_river_edges()
        if rivers:
            strip = self._river_bank_strip(rivers)
            crops_off = []
            for crop in crops:
                if strip is not None and crop.intersects(strip):
                    crop = crop.difference(strip)
                if crop is not None and not crop.is_empty:
                    crops_off.append(crop)
            water_ids = {id(g) for g in getattr(self, "_water_ground", []) or []} | set(
                getattr(self, "_water_layer_ids", set()) or set())
            reed_clear = [g for g in lines_clear if id(g) not in water_ids]
            self._shrub_river_ground = (
                ground(lines_clear, river_closed + crops_off),
                ground(reed_clear, river_closed + crops_off),
            )
        return (ground(lines_clear, closed + mown), ground(poles_clear, closed + mown),
                ground(lines_clear, closed))

    def _field_ditch_keep_off(self, water_beds):
        """``water_beds`` without the cells the field ditches cut (#488)."""
        if getattr(self, "field_ditch_mask", None) is None:
            return water_beds
        own = self._terrain_mask(self.field_ditch_mask, "Field-ditch")
        if own is None or not own.any():
            return water_beds
        from services.forest_planter import GroundMask

        beds = self._terrain_mask(getattr(self, "water_bed_mask", None), "Water-bed")
        ditches = self._terrain_mask(getattr(self, "ditch_mask", None), "Ditch")
        mask = None if ditches is None else (ditches & ~own)
        if beds is not None:
            mask = beds if mask is None else (mask | beds)
        if mask is None or not mask.any():
            return None
        return GroundMask(mask, self.cell_size)

    # --- planting and writing ---------------------------------------------

    def _plant_shrub_lines(self, pending, heights, terrain, clear, water_beds):
        """Plant every shrub line (#480). Returns one ``PlantedForest`` whose
        kinds index ``SHRUB_LINE_SPECIES``; written by ``_write_shrub_lines``."""
        from services.forest_planter import _EMPTY, forest_seed
        from services.shrub_lines import plant_lines, plant_round_points

        self.shrub_line_counts = {}
        if (not SHRUB_LINES_ENABLED or not getattr(self, "plant_trees", True)
                or not getattr(self, "plant_shrub_lines", True)):
            return _EMPTY
        parts = []
        counts = {}
        try:
            lines_ground, poles_ground, ponds_ground = self._shrub_line_ground(
                pending, clear, water_beds, terrain)
        except Exception:  # noqa: BLE001
            logger.warning("Shrub lines: could not gather the ground to keep off", exc_info=True)
            return _EMPTY
        ditches = self._terrain_mask(getattr(self, "ditch_mask", None), "Ditch")
        ditch_mask = None
        if ditches is not None and ditches.any():
            from services.forest_planter import GroundMask
            ditch_mask = GroundMask(ditches, self.cell_size)

        def seed(what):
            return forest_seed(f"{SHRUB_LINE_SEED}|{what}", self.map_name)

        def step(what, fn, species):
            try:
                planted = fn()
                remapped = _remap(planted, species) if len(planted) else planted
            except Exception:  # noqa: BLE001 - one kind of line must not cost the others
                logger.warning(f"Shrub lines: the {what} lines were skipped", exc_info=True)
                counts[what] = 0
                return
            counts[what] = len(planted)
            if len(planted):
                parts.append(remapped)

        # Ponds first (the owner's order), then roads, railways, poles.
        ponds = self._shrub_pond_edges()
        step("ponds", lambda: plant_lines(ponds, POND_PROFILE, POND_SPECIES, heights,
                                          seed("ponds"), ponds_ground, ditches=water_beds,
                                          ditch_search_m=POND_BED_SEARCH_M), POND_SPECIES)
        # #600: reeds at the water's edge of streams and rivers, then the
        # willow, hazel and alder along the bank (open ground here; inside a
        # planted forest below, with the forest-road band).
        rivers = self._shrub_river_edges()
        river_grounds = getattr(self, "_shrub_river_ground", None)
        if rivers and river_grounds is not None:
            from services.shrub_lines import Edge

            bank_ground, reed_ground = river_grounds
            reed_edges = [Edge(e.coords, start_m=max(0.0, e.start_m - RIVER_REED_IN_WATER_M),
                               key=e.key) for e in rivers]
            step("river_reeds", lambda: plant_lines(
                reed_edges, RIVER_REED_PROFILE, RIVER_REED_SPECIES, heights,
                seed("river reeds"), reed_ground, others=reed_edges), RIVER_REED_SPECIES)
            step("river_banks", lambda: plant_lines(
                rivers, RIVER_BANK_PROFILE, RIVER_BANK_SPECIES, heights,
                seed("river banks"), bank_ground, others=rivers), RIVER_BANK_SPECIES)
        roads, trails = self._shrub_road_edges()
        everything = roads + trails
        step("roads", lambda: plant_lines(
            roads, scaled(ROAD_PROFILE, OPEN_EDGE_DENSITY_FACTOR), ROAD_SPECIES, heights,
            seed("roads"), lines_ground,
            ditches=ditch_mask, ditch_search_m=ROAD_DITCH_SEARCH_M,
            others=everything), ROAD_SPECIES)
        step("trails", lambda: plant_lines(
            trails, scaled(TRAIL_PROFILE, OPEN_EDGE_DENSITY_FACTOR), ROAD_SPECIES, heights,
            seed("trails"), lines_ground,
            others=everything), ROAD_SPECIES)
        forest_ground, wood_union = getattr(self, "_shrub_forest_ground", (None, None))
        if FOREST_ROAD_LINES_ENABLED and wood_union is not None and not wood_union.is_empty:
            import shapely

            from services.enfusion_project_generator import _subset_planted

            shapely.prepare(wood_union)

            def in_forest(planted):
                # only inside a planted forest (#487): its trees are written
                # before the lines, which keep TREE_MIN_SPACING_M off them
                if not len(planted):
                    return planted
                return _subset_planted(planted, shapely.contains_xy(wood_union, planted.x, planted.z))
            step("forest_roads", lambda: in_forest(plant_lines(
                roads, planted_profile(FOREST_ROAD_PROFILE), FOREST_ROAD_SPECIES, heights, seed("forest roads"),
                forest_ground, ditches=ditch_mask, ditch_search_m=ROAD_DITCH_SEARCH_M,
                ditch_exact=FOREST_ROAD_DITCH_EXACT,
                others=everything)), FOREST_ROAD_SPECIES)
            step("forest_trails", lambda: in_forest(plant_lines(
                trails, planted_profile(FOREST_TRAIL_PROFILE), FOREST_TRAIL_SPECIES, heights, seed("forest trails"),
                forest_ground, others=everything)), FOREST_TRAIL_SPECIES)
            if rivers:
                # #600: the bushes along the water inside a planted forest.
                step("forest_river_banks", lambda: in_forest(plant_lines(
                    rivers, planted_profile(RIVER_FOREST_BANK_PROFILE), RIVER_BANK_SPECIES, heights,
                    seed("forest river banks"), forest_ground, others=rivers)), RIVER_BANK_SPECIES)
        strip_ground, crop_union = getattr(self, "_shrub_strip_ground", (None, None))
        if FIELD_STRIP_LINES_ENABLED and crop_union is not None and not crop_union.is_empty:
            def strip_line():
                import shapely

                from services.enfusion_project_generator import _subset_planted
                from config.roads import (
                    ROAD_DITCH_BOTTOM_M, ROAD_DITCH_INNER_M, ROAD_DITCH_OUTER_M,
                )
                edges = self._field_strip_edges()
                planted = plant_lines(
                    edges, scaled(FIELD_STRIP_PROFILE, OPEN_EDGE_DENSITY_FACTOR), ROAD_SPECIES,
                    heights, seed("field strips"),
                    strip_ground, others=edges, ditches=ditch_mask,
                    ditch_fixed=(ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M / 2.0,
                                 ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M))
                if not len(planted):
                    return planted
                # only where the strip runs beside a crop field: the line's
                # point is inside the raw field, which the strip was cut from
                return _subset_planted(planted, shapely.contains_xy(crop_union, planted.x, planted.z))
            step("field_strips", strip_line, ROAD_SPECIES)
        field_ditches = self._field_ditch_edges()
        if field_ditches:
            from config.field_ditches import (
                FIELD_DITCH_SHRUB_BANDS, FIELD_DITCH_SHRUB_GAP_SHARE, FIELD_DITCH_SHRUB_GRAIN_M,
            )
            from config.shrub_lines import EdgeProfile

            profile = EdgeProfile(bands=FIELD_DITCH_SHRUB_BANDS, grain_m=FIELD_DITCH_SHRUB_GRAIN_M,
                                  gap_share=FIELD_DITCH_SHRUB_GAP_SHARE)
            profile = scaled(profile, OPEN_EDGE_DENSITY_FACTOR)
            # #488: the ground is _shrub_line_ground's for these lines: a road
            # or track the ditch meets keeps its clear ground, a pipe end its
            # ring (``_culvert_xz``), a house its garden.
            ditch_ground = getattr(self, "_shrub_ditch_ground", None) or lines_ground
            step("field_ditches", lambda: plant_lines(
                field_ditches, profile, FIELD_DITCH_SPECIES, heights, seed("field ditches"),
                ditch_ground), FIELD_DITCH_SPECIES)
        rails = self._shrub_rail_edges()
        step("railways", lambda: plant_lines(
            rails, RAIL_PROFILE, ROAD_SPECIES, heights, seed("railways"), lines_ground,
            max_slope_deg=RAIL_SLOPE_MAX_DEG), ROAD_SPECIES)
        poles = [
            (p["coords"][0], p["coords"][2])
            for p in ((getattr(self, "power_result", None) or {}).get("poles") or [])
            if not p.get("station")
        ]
        step("poles", lambda: plant_round_points(
            poles, POLE_SHRUBS_PER_POLE, POLE_RADIUS_M, POLE_SPECIES, heights,
            seed("poles"), poles_ground), POLE_SPECIES)
        self.shrub_line_counts = counts
        from services.enfusion_project_generator import _concat_planted
        return _concat_planted(parts)

    def _write_shrub_lines(self, planted, stands) -> int:
        """Drop the shrubs that stand on a stone or too near a planted tree,
        then write the rest as top-level trees (y 0, as #392's). Returns how
        many."""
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
        shrubs = _subset_planted(planted, keep)
        if not len(shrubs):
            return 0
        self.shrub_line_counts = {**(self.shrub_line_counts or {}), "written": len(shrubs)}
        self._extras_text += (
            "\n// Shrub lines (#480): bushes and young trees along roads, ponds and\n"
            "// railways, ditches between fields and at the foot of power-line poles,\n"
            "// along roads through forest (#487), and reeds and bank plants along\n"
            "// streams and rivers (#600).\n"
            + self._single_tree_blocks(shrubs, SHRUB_LINE_SPECIES) + "\n"
        )
        return len(shrubs)
