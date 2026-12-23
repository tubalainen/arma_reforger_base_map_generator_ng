"""Level ground under the pack's petrol stations and bus stops (issue #766).

A petrol station, its canopy and a bus shelter are made for level ground:
their floor is a few centimetres above it, so ground that rises inside the
box comes up through the asphalt. The landmarks are placed when the project
is written, long after the heightmap is; these few are therefore placed
here, in the heightmap step, by the same rules
(``services.landmarks.place_by_roads``), and their ground is made flat:

* at the height of the shop for a canopy, else of the road where it runs
  close by, else at the median of the ground under it;
* never on water, a road, a rail bed or a building's own ground, except the
  station's own shop where the whole yard can be made level (#773), and not at
  all when it would move the ground more than ``PREPARED_MAX_CHANGE_M``: the
  object is then placed later, where the ground allows it.

The project generator writes the objects where they were put here, the
surface masks pave the ``aprons``, and nothing grows on them.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from config.scandi_landmarks import (
    APRON_REACH_M,
    APRON_ROAD_REACH_M,
    FUEL_SHOP_REACH_M,
    PREPARED_DRIVE_MAX_CHANGE_M,
    PREPARED_KINDS,
    PREPARED_LEVEL_ENOUGH_M,
    PREPARED_MAX_CHANGE_M,
    PREPARED_RING_M,
    PREPARED_RING_PER_M,
    PREPARED_ROAD_LEVEL_REACH_M,
    PREPARED_ROAD_MARGIN_M,
)

logger = logging.getLogger(__name__)


@dataclass
class PreparedGround:
    """``groups``: the spots of each landmark by ``spot_key``; ``aprons``:
    the paved ground (terrain metres) by the same key; ``levelled``: the
    boxes, yards and drives whose ground was made level."""

    groups: dict[tuple, list] = field(default_factory=dict)
    aprons: dict[tuple, object] = field(default_factory=dict)
    levelled: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def levelled_mask(prepared: Optional[PreparedGround], shape: tuple[int, int], cell: float):
    """The vertices of the ground ``prepared`` levelled, for a later step to
    leave as they are (#795), or None."""
    if prepared is None or not prepared.levelled:
        return None
    mask = np.zeros(shape, dtype=bool)
    for poly in prepared.levelled:
        window = _needed(poly, shape, cell)
        if window is not None:
            mask[window[0], window[1]] |= window[2]
    return mask


def _rail_beds(rail_features: Optional[dict], transformer) -> list:
    """The ground under the track beds (``railways.bed_features``)."""
    from shapely.geometry import LineString

    from config.railways import RAIL_BED_WIDTH_PROP
    from services.barriers import _local_line

    out = []
    for feature in (rail_features or {}).get("features") or []:
        local = _local_line((feature.get("geometry") or {}).get("coordinates") or [], transformer)
        if len(local) >= 2:
            width = float((feature.get("properties") or {}).get(RAIL_BED_WIDTH_PROP) or 0.0)
            out.append(LineString(local).buffer(max(width, 1.0) / 2.0))
    return out


def spot_key(spot) -> tuple:
    return spot.kind, spot.osm_type, spot.osm_id


def _yes(value) -> bool:
    return str(value or "no").lower() not in ("no", "false", "0")


def _built_roads(road_features: Optional[dict], transformer) -> list:
    """The classified roads as ``StopRoad``s in terrain metres."""
    from shapely.geometry import LineString

    from services.barriers import _local_line
    from services.landmarks import StopRoad

    def number(value) -> float:
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0

    out = []
    for feature in (road_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        lines = {"LineString": [geom.get("coordinates")],
                 "MultiLineString": geom.get("coordinates")}.get(geom.get("type"), [])
        width = max(number(props.get("built_width_m")), number(props.get("inferred_width_m"))) or 4.0
        for coords in lines:
            local = _local_line(coords or [], transformer)
            if len(local) >= 2:
                out.append(StopRoad(LineString(local), width / 2.0, props.get("highway") or "",
                                    _yes(props.get("bridge")), _yes(props.get("tunnel"))))
    return out


def _to_road(box, road) -> Optional[object]:
    """The ground between ``box`` and ``road``: the box's side towards it,
    drawn straight out to the road's middle."""
    from shapely.geometry import Polygon

    corners = list(box.exterior.coords)[:4]
    a, b = min(((corners[i], corners[(i + 1) % 4]) for i in range(4)),
               key=lambda e: road.line.distance(
                   type(box.centroid)((e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2)))
    feet = [road.line.interpolate(road.line.project(type(box.centroid)(p))) for p in (b, a)]
    strip = Polygon([a, b] + [(f.x, f.y) for f in feet])
    return strip if strip.is_valid and not strip.is_empty else None


def _slope(box, road, at_box: float, at_road: float):
    """The height of an even slope from ``box`` to the road's edge."""
    import shapely

    def level(xs, zs):
        points = shapely.points(xs, zs)
        near = shapely.distance(box, points)
        far = np.maximum(shapely.distance(road.line, points) - road.half, 0.0)
        return at_box + (at_road - at_box) * near / np.maximum(near + far, 1e-6)

    return level


def _needed(poly, shape: tuple[int, int], cell: float):
    """``(rows, cols, mask)``: the vertices of every terrain cell ``poly``
    touches, as a window and a mask in it, with room round it for the ring."""
    import shapely

    rows, cols = shape
    x0, z0, x1, z1 = poly.bounds
    room = int(math.ceil(max(PREPARED_RING_M, PREPARED_RING_PER_M * max(
        PREPARED_DRIVE_MAX_CHANGE_M, *PREPARED_MAX_CHANGE_M.values())) / cell)) + 2
    c0, c1 = max(int(x0 / cell) - room, 0), min(int(x1 / cell) + room + 2, cols)
    r0 = max(rows - 1 - int(z1 / cell) - room - 1, 0)
    r1 = min(rows - 1 - int(z0 / cell) + room + 1, rows)
    if c1 <= c0 or r1 <= r0:
        return None
    xs = np.arange(c0, c1) * cell
    zs = (rows - 1 - np.arange(r0, r1)) * cell
    gx, gz = np.meshgrid(xs, zs)
    cells = shapely.box(gx - cell, gz - cell, gx + cell, gz + cell)
    shapely.prepare(poly)
    return slice(r0, r1), slice(c0, c1), shapely.intersects(poly, cells)


def _level(elevation, poly, level, limit: float, keep, cell: float, ours=None) -> bool:
    """Flatten the ground under ``poly`` at ``level`` (None: its median; a
    function of the vertices' ``(x, z)``: a slope) in ``elevation``, in place. False, and nothing moved, when the ground would
    change more than ``limit``, or none of it is free and it is not level.
    ``ours``: kept ground that may move all the same."""
    from scipy import ndimage

    window = _needed(poly, elevation.shape, cell)
    if window is None:
        return False
    rows, cols, need = window
    ground = elevation[rows, cols]
    free = ~keep[rows, cols]
    if ours is not None:
        free |= ours[rows, cols]
    inside = need & free
    if not inside.any():                 # a road's or a pad's own: level already?
        return bool(need.any()) and float(np.ptp(ground[need])) <= PREPARED_LEVEL_ENOUGH_M
    if level is None:
        level = float(np.median(ground[inside]))
    elif callable(level):
        xs = np.arange(cols.start, cols.stop) * cell
        zs = (elevation.shape[0] - 1 - np.arange(rows.start, rows.stop)) * cell
        level = level(*np.meshgrid(xs, zs))
    change = level - ground
    largest = float(np.abs(change[inside]).max())
    if largest > limit:
        return False
    ring = max(PREPARED_RING_M, PREPARED_RING_PER_M * largest)
    away = ndimage.distance_transform_edt(~need) * cell
    weight = np.clip(1.0 - away / ring, 0.0, 1.0) * free
    elevation[rows, cols] = ground + change * weight
    keep[rows, cols] |= need
    return True


def prepare_ground(
    elevation: np.ndarray, landmarks: Optional[dict], buildings: Optional[list], transformer,
    cell_size_m: float, road_features: Optional[dict], object_packs, country: Optional[str],
    keep_mask: np.ndarray, wet_mask: Optional[np.ndarray] = None,
    shop_mask: Optional[np.ndarray] = None, rail_features: Optional[dict] = None,
) -> tuple[np.ndarray, Optional[PreparedGround]]:
    """``(elevation, prepared)``: the petrol stations, price signs and stops
    with a shelter placed, and the ground under them levelled.
    ``(elevation, None)`` on a map without the pack or without any.

    ``elevation`` is changed in place (a large map's is a file of
    gigabytes), and so is ``keep_mask``: ground that is not moved (water,
    roads, rail beds, buildings' ground), to which the levelled is added.
    ``wet_mask``: ground nothing is placed on. ``shop_mask``: the ground of
    the petrol stations' shops and of nothing else in ``keep_mask``; it is
    levelled with the canopy's yard, at the height the shop stands at (#773).
    ``rail_features``: the railways with a bed (WGS84); like water, no drive
    crosses one."""
    import shapely
    from shapely.geometry import Point, Polygon

    from config.scandi_objects import SCANDI_PACK_KEY
    from services.building_pads import _bilinear, place_building
    from services.building_yards import building_box_ring
    from services.landmarks import (
        footprint, hold_claimed_buildings, place_by_roads, plan_landmarks,
    )
    from services.street_objects import RoadIndex, town_test, use_pack

    if SCANDI_PACK_KEY not in tuple(object_packs or ()):
        return elevation, None
    features = (landmarks or {}).get("features") or []
    spots, _ = plan_landmarks(landmarks, transformer, transformer.terrain_size_m) if features else ([], {})
    spots = [s for s in spots if s.kind in PREPARED_KINDS and (s.kind != "bus_stop" or s.shelter)]
    if not spots:
        return elevation, None

    boxes, shops = [], []
    for building in hold_claimed_buildings(features, buildings or [])[1]:
        prefab = building.get("enfusion_prefab")
        placed = place_building(building, transformer) if prefab else None
        if placed is None:
            continue
        box = Polygon(building_box_ring(placed, prefab))
        boxes.append(box)
        if building.get("shop_group") == "fuel":
            shops.append(box)
    town = town_test([(b.centroid.x, b.centroid.y) for b in boxes])
    roads = _built_roads(road_features, transformer)
    rails = _rail_beds(rail_features, transformer)

    def wet(poly) -> bool:
        window = None if wet_mask is None else _needed(poly, elevation.shape, cell_size_m)
        return window is not None and bool((wet_mask[window[0], window[1]] & window[2]).any())

    # A little further out than the roads are, as the written spline may
    # run a few centimetres beside the mapped line.
    wide = [replace(r, half=r.half + PREPARED_ROAD_MARGIN_M) for r in roads]
    spots = place_by_roads(use_pack(spots, town, country), wide,
                           [("building", b) for b in boxes], None, {})
    groups: dict[tuple, list] = {}
    for spot in spots:
        groups.setdefault(spot_key(spot), []).append(spot)

    out, keep = elevation, keep_mask
    index = RoadIndex(roads)
    prepared = PreparedGround(stats={"levelled": 0, "too_steep": 0})
    order = list(PREPARED_KINDS)
    for key, group in sorted(groups.items(), key=lambda g: order.index(g[0][0])):
        kind = key[0]
        # The group's first is its largest: the station, canopy or shelter.
        box = footprint(group[0])
        if kind == "bus_stop" and len(group) == 1 and group[0].prefab == group[0].sign:
            continue                              # no room for the shelter
        if _needed(box, out.shape, cell_size_m) is None or wet(box):
            continue

        def height(point) -> Optional[float]:
            col, row = point.x / cell_size_m, out.shape[0] - 1 - point.y / cell_size_m
            if not (0 <= col <= out.shape[1] - 1 and 0 <= row <= out.shape[0] - 1):
                return None
            return float(_bilinear(out, col, row))

        road = index.nearest(box.centroid, math.inf, "street" if kind.startswith("fuel") else "any")
        gap = road.line.distance(box) - road.half if road is not None else math.inf
        level = None
        if gap <= PREPARED_ROAD_LEVEL_REACH_M:
            level = height(road.line.interpolate(road.line.project(box.centroid)))
        shop = None
        if kind == "fuel_canopy":
            shop = min((s for s in shops if s.distance(box) <= FUEL_SHOP_REACH_M),
                       key=box.distance, default=None)
            if shop is not None:
                level = height(shop.centroid)
        yard = box if shop is None else shapely.union_all([box, shop]).convex_hull
        limit = PREPARED_MAX_CHANGE_M[kind]
        # With the shop's own ground, else round it, else the canopy's alone.
        if ((shop is not None and shop_mask is not None
             and _level(out, yard, level, limit, keep, cell_size_m, shop_mask))
                or _level(out, yard, level, limit, keep, cell_size_m)):
            prepared.levelled.append(yard)
        elif yard is not box and _level(out, box, None, limit, keep, cell_size_m):
            prepared.levelled.append(box)
        else:
            prepared.stats["too_steep"] += 1
            continue
        prepared.stats["levelled"] += 1
        prepared.groups[key] = group
        reach = APRON_REACH_M.get(kind)
        if reach:
            parts = [yard.buffer(reach, join_style="mitre")]
            if kind != "bus_stop" and gap <= APRON_ROAD_REACH_M and not any(
                    r.highway == "service" and r.line.distance(yard) <= reach + r.half for r in roads):
                drive = _to_road(box, road)
                if drive is not None and (wet(drive) or any(
                        g.intersects(drive) for g in boxes + rails)):
                    drive = None
                ends = height(box.centroid), height(
                    road.line.interpolate(road.line.project(box.centroid)))
                if drive is not None and None not in ends and _level(
                        out, drive, _slope(box, road, *ends), PREPARED_DRIVE_MAX_CHANGE_M,
                        keep, cell_size_m):
                    parts.append(drive)
                    prepared.levelled.append(drive)
            prepared.aprons[key] = shapely.union_all([p for p in parts if p is not None])
    return out, prepared


def prepare_ground_step(
    elevation, objects: Optional[dict], buildings, transformer, metadata: dict,
    cell_size_m: float, road_features, road_features_wgs84, water_mask, street_bed, job=None,
    rail_features=None,
):
    """The heightmap step's call, with the kept ground built as
    ``site_pads.level_site_pads_step`` builds it. ``objects``:
    ``{"landmarks", "object_packs", "country"}`` or None. ``road_features``:
    the roads in the raster's CRS, for the kept ground; ``rail_features``:
    the railways with a bed, in WGS84. A failure is
    logged and leaves the terrain, and the objects to be placed later."""
    from config.scandi_objects import FUEL_SHOP, SCANDI_PACK_KEY

    if not objects or SCANDI_PACK_KEY not in (objects.get("object_packs") or ()) or not (
            objects.get("landmarks") or {}).get("features"):
        return elevation, None
    if transformer is None or not metadata.get("warped_to_terrain"):
        return elevation, None
    try:
        from scipy import ndimage

        from services.building_pads import building_ground_masks
        from services.heightmap_generator import _built_roads_mask, terrain_raster_bounds
        from services.landmarks import hold_claimed_buildings

        keep = np.zeros(elevation.shape, dtype=bool)
        wet = water_mask if water_mask is not None and water_mask.any() else None
        if wet is not None:
            keep |= ndimage.binary_dilation(wet, iterations=4)
        bbox = terrain_raster_bounds(metadata, transformer)
        if bbox and (road_features or {}).get("features"):
            built = _built_roads_mask(road_features, elevation.shape, bbox, cell_size_m)
            if built is not None:
                keep |= built
        if street_bed is not None and street_bed.shape == elevation.shape:
            keep |= street_bed
        # #773: the pack's own shop may be levelled with its yard. That never
        # seats it worse: its origin is 0.2 m from the middle of its box, whose
        # height the ground gets, so it stands as high as it did, and the ground
        # there was no lower and no higher than under the rest of the box. A
        # road mapped under it stays as it is, like every road, and the shop's
        # ground is then only level beside that.
        # A building that is the canopy itself (#812) has no ground of its own.
        canopies = [f for f in objects["landmarks"]["features"]
                    if (f.get("properties") or {}).get("kind") == "fuel_canopy"]
        standing = hold_claimed_buildings(canopies, buildings or [])[1]
        shops = [b for b in standing if b.get("enfusion_prefab") == FUEL_SHOP]
        others = [b for b in standing if b.get("enfusion_prefab") != FUEL_SHOP]
        ground = building_ground_masks(others, transformer, elevation.shape, cell_size_m)
        if ground is not None:
            keep |= ground[1]
        ground = building_ground_masks(shops, transformer, elevation.shape, cell_size_m)
        shop_ground = None
        if ground is not None:
            shop_ground = ground[1] & ~keep
            keep |= ground[1]
        result, prepared = prepare_ground(
            elevation, objects.get("landmarks"), buildings, transformer, cell_size_m,
            road_features_wgs84, objects["object_packs"], objects.get("country"), keep,
            None if wet is None else wet.astype(bool), shop_ground, rail_features)
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Levelling the ground under petrol stations and bus stops failed", exc_info=True)
        return elevation, None
    if prepared is not None:
        logger.info(f"Prepared ground (#766): {prepared.stats}")
        if job and prepared.stats["levelled"]:
            job.add_log(f"Levelled the ground under {prepared.stats['levelled']} petrol station "
                        "part(s) and bus stop(s)")
    return result, prepared


def apron_features(prepared: Optional[PreparedGround], origin: tuple[float, float]) -> list[dict]:
    """The aprons in the masks' projected CRS (local metres + ``origin``)."""
    from shapely.affinity import translate
    from shapely.geometry import mapping

    return [{"type": "Feature", "geometry": mapping(translate(area, *origin)),
             "properties": {"surface": "asphalt", "osm_id": key[2]}}
            for key, area in (prepared.aprons.items() if prepared else ())]
