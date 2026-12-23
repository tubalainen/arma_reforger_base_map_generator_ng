"""Level ground under sports pitches and running tracks (#565).

A pitch is flat. The DEM under one is not quite: a football pitch on a 2 %
slope falls a metre and a half end to end, and a tennis court drawn over a
lidar DEM keeps every bump of the fence and the bank beside it. Like a
building's pad (``services.building_pads``) the ground is made flat at the
median height of the natural ground inside the area, and returns to the
natural terrain over a ring outside it.

Run after the buildings are seated, and it never moves the ground a building
stands on (its box and the apron of ``BUILDING_PAD_GROW_M`` round it,
``building_pads.building_ground_masks``), so the buildings' promise holds as
it did: no building ends with more open ground under it than before. Water
and its banks, streets, rail beds and bridge decks keep their ground too.

Which areas, and how far: ``config.sites`` (``SITE_PAD_*``). The input is the
land use as fetched (lon/lat); the terrain is the warped raster, one value per
vertex, row 0 north, as ``transformer.transform_points`` resolves against.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from config.buildings import BUILDING_PAD_RING_PER_M, BUILDING_PAD_ROAD_STEP_M
from config.sites import (
    SITE_PAD_MAX_AREA_M2,
    SITE_PAD_MAX_CHANGE_M,
    SITE_PAD_RING_M,
    SITE_PAD_RING_PER_M,
    SITE_PAD_SKIP_SPORTS,
    SITE_PAD_TYPES,
)

logger = logging.getLogger(__name__)


def _empty_stats() -> dict:
    return {
        "considered": 0,
        "levelled": 0,
        "too_steep": 0,
        "too_large": 0,
        "skipped_sport": 0,
        "blocked": 0,
        "near_road": 0,
        "max_cut_m": 0.0,
        "max_fill_m": 0.0,
        "changed_vertices": 0,
        "building_vertices_moved": 0,
    }


def pad_candidates(land_use: Optional[dict]) -> list[dict]:
    """The land-use features that get a pad: pitches and tracks drawn as
    areas, of a sport played on flat ground."""
    out = []
    for feature in (land_use or {}).get("features") or []:
        props = feature.get("properties") or {}
        if props.get("type") not in SITE_PAD_TYPES:
            continue
        if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
            continue
        out.append(feature)
    return out


def _local_polygon(geometry: dict, transformer):
    """A lon/lat GeoJSON (Multi)Polygon in terrain metres (x east, z north)."""
    from shapely.geometry import MultiPolygon, Polygon

    def ring(coords):
        points = transformer.transform_points(
            [{"x": float(c[0]), "y": float(c[1]), "z": 0} for c in coords if len(c) >= 2]
        )
        return [(p["x"], p["z"]) for p in points]

    rings_list = (
        [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    )
    parts = []
    for rings in rings_list:
        if not rings:
            continue
        shell = ring(rings[0])
        if len(shell) < 4:
            continue
        poly = Polygon(shell, [h for h in (ring(r) for r in rings[1:]) if len(h) >= 4])
        parts.append(poly if poly.is_valid else poly.buffer(0))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiPolygon(
        [g for p in parts for g in getattr(p, "geoms", [p])]
    )


def level_site_pads(
    elevation: np.ndarray,
    land_use: Optional[dict],
    transformer,
    cell_size_m: float,
    keep_mask: Optional[np.ndarray] = None,
    building_mask: Optional[np.ndarray] = None,
    road_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """Flatten the ground under every pitch and track of ``land_use``.

    Returns ``(new elevation, stats)``; the input is not modified.

    * ``keep_mask`` (truthy = keep): water and its banks, streets, rail beds,
      bridge decks. Never rewritten, and not read for a pad's height.
    * ``building_mask``: the ground the buildings stand on, with their
      aprons. Never rewritten, so a building's seat is as the buildings step
      left it; ``building_vertices_moved`` in the stats counts what was
      rewritten there and is 0 by construction.
    * ``road_mask``: the built roads (#712, owner 2026-12-20: every built
      road). Kept like ``keep_mask``; besides, the ground is met on a bank
      of at most 1 in ``BUILDING_PAD_RING_PER_M`` down to them, and a pad
      whose own ground would change more than that bank allows (plus
      ``BUILDING_PAD_ROAD_STEP_M``) is withdrawn (``near_road``): no road
      in a trench beside a pitch, the rule the building pads follow.

    Per area: the pad is flat at the median natural height of the free
    vertices inside it. One that would move any of them more than
    ``SITE_PAD_MAX_CHANGE_M`` is not cut (``too_steep``), nor is one larger
    than ``SITE_PAD_MAX_AREA_M2`` (``too_large``) or for a sport in
    ``SITE_PAD_SKIP_SPORTS``. Round it the ground returns to the natural
    terrain over ``max(SITE_PAD_RING_M, SITE_PAD_RING_PER_M * largest)``
    metres. Where rings meet, each vertex takes the average of what the pads
    ask of it, weighted by nearness, so the order of the areas does not
    matter; where pads overlap, the higher one wins. Every decision reads the
    natural terrain.
    """
    import shapely

    stats = _empty_stats()
    candidates = pad_candidates(land_use)
    if not candidates or transformer is None or cell_size_m <= 0:
        return elevation, stats

    height, width = elevation.shape
    roads = None
    road_reach = None       # metres to the nearest kept road, when needed
    if road_mask is not None and road_mask.shape == elevation.shape and road_mask.any():
        roads = road_mask.astype(bool)
    kept = None
    for mask in (keep_mask, building_mask, roads):
        if mask is not None and mask.shape == elevation.shape and mask.any():
            kept = mask.astype(bool) if kept is None else (kept | mask.astype(bool))

    # Each pad: its vertex window, the change it asks of each vertex and the
    # weight of the ask, and the vertices it claims (its inside).
    asks: list[tuple[slice, slice, np.ndarray, np.ndarray]] = []
    claims: list[tuple[slice, slice, np.ndarray, float]] = []
    for feature in candidates:
        props = feature.get("properties") or {}
        sports = {s.strip().lower() for s in (props.get("sport") or "").split(";") if s.strip()}
        try:
            polygon = _local_polygon(feature["geometry"], transformer)
        except Exception:  # noqa: BLE001 - one bad outline must not cost the step
            logger.warning("Could not read a pitch outline", exc_info=True)
            continue
        if polygon is None or polygon.is_empty:
            continue
        stats["considered"] += 1
        if sports & SITE_PAD_SKIP_SPORTS:
            stats["skipped_sport"] += 1
            continue
        if polygon.area > SITE_PAD_MAX_AREA_M2:
            stats["too_large"] += 1
            continue

        minx, minz, maxx, maxz = polygon.bounds
        # The widest a ring can be, so the window holds it whatever the cut.
        reach = max(SITE_PAD_RING_M, SITE_PAD_RING_PER_M * SITE_PAD_MAX_CHANGE_M) + cell_size_m
        col0 = max(int(math.floor((minx - reach) / cell_size_m)), 0)
        col1 = min(int(math.ceil((maxx + reach) / cell_size_m)) + 1, width)
        k0 = max(int(math.floor((minz - reach) / cell_size_m)), 0)
        k1 = min(int(math.ceil((maxz + reach) / cell_size_m)) + 1, height)
        if col0 >= col1 or k0 >= k1:
            continue
        rows = slice(height - k1, height - k0)
        cols = slice(col0, col1)
        xs = np.arange(col0, col1, dtype=np.float64) * cell_size_m
        zs = ((height - 1) - np.arange(rows.start, rows.stop, dtype=np.float64)) * cell_size_m
        gx, gz = np.meshgrid(xs, zs)
        dist = shapely.distance(polygon, shapely.points(gx.ravel(), gz.ravel())).reshape(gx.shape)
        inside = dist <= 1e-9
        natural = elevation[rows, cols]
        free = inside if kept is None else (inside & ~kept[rows, cols])
        if not free.any():
            stats["blocked"] += 1
            continue
        pad = float(np.median(natural[free]))
        largest = float(np.abs(natural[free] - pad).max())
        if largest > SITE_PAD_MAX_CHANGE_M:
            stats["too_steep"] += 1
            continue
        if roads is not None:
            if road_reach is None:
                # Read only against a change of at most
                # SITE_PAD_MAX_CHANGE_M (a pad that would change more was
                # passed over above, and no ring asks for more than its
                # pad): a road further off than that change's bank neither
                # withdraws a pad nor holds a ring back. So the distance is
                # worked out that far and a cell more, tile by tile
                # (services.utils.tiles), as the building pads do, and not
                # over the whole map (10 s of a 16 km map).
                from services.utils.tiles import edt_within

                road_reach = edt_within(
                    roads,
                    math.ceil(SITE_PAD_MAX_CHANGE_M * BUILDING_PAD_RING_PER_M / cell_size_m) + 1,
                    scale=cell_size_m, invert=True,
                )
            allowed = road_reach[rows, cols] / BUILDING_PAD_RING_PER_M + BUILDING_PAD_ROAD_STEP_M
            if (np.abs(natural - pad) > allowed)[free].any():
                stats["near_road"] += 1
                stats["blocked"] += 1
                continue
        ring_m = max(SITE_PAD_RING_M, SITE_PAD_RING_PER_M * largest)
        weight = np.clip(1.0 - dist / ring_m, 0.0, 1.0)
        change = np.clip(pad - natural, -largest, largest)
        asks.append((rows, cols, weight, change))
        claims.append((rows, cols, inside, pad))
        stats["levelled"] += 1

    if not claims:
        _log(stats)
        return elevation, stats

    # Work in the rectangle that holds every pad and its ring.
    r0 = min(a[0].start for a in asks)
    r1 = max(a[0].stop for a in asks)
    c0 = min(a[1].start for a in asks)
    c1 = max(a[1].stop for a in asks)
    natural = elevation[r0:r1, c0:c1]
    asked = np.zeros(natural.shape, dtype=np.float64)
    weights = np.zeros(natural.shape, dtype=np.float64)
    for rows, cols, weight, change in asks:
        where = (slice(rows.start - r0, rows.stop - r0), slice(cols.start - c0, cols.stop - c0))
        asked[where] += weight * weight * change
        weights[where] += weight
    out = natural.astype(np.float64).copy()
    moved = weights > 0
    change = np.zeros(natural.shape, dtype=np.float64)
    change[moved] = asked[moved] / weights[moved]
    if road_reach is not None:
        # The ring meets a road on a bank of at most 1 in RING_PER_M.
        cap = road_reach[r0:r1, c0:c1] / BUILDING_PAD_RING_PER_M
        np.clip(change, -cap, cap, out=change)
    out[moved] += change[moved]
    claim = np.full(natural.shape, -np.inf)
    for rows, cols, inside, pad in claims:
        where = (slice(rows.start - r0, rows.stop - r0), slice(cols.start - c0, cols.stop - c0))
        view = claim[where]
        view[inside] = np.maximum(view[inside], pad)
    claimed = np.isfinite(claim)
    out[claimed] = claim[claimed]
    if kept is not None:
        window_kept = kept[r0:r1, c0:c1]
        out[window_kept] = natural[window_kept]
    result = elevation.copy()
    result[r0:r1, c0:c1] = out.astype(elevation.dtype)

    delta = result[r0:r1, c0:c1].astype(np.float64) - natural
    stats["max_cut_m"] = round(float(max(-delta.min(), 0.0)), 2)
    stats["max_fill_m"] = round(float(max(delta.max(), 0.0)), 2)
    stats["changed_vertices"] = int(np.count_nonzero(np.abs(delta) > 1e-4))
    if building_mask is not None and building_mask.shape == elevation.shape:
        stats["building_vertices_moved"] = int(np.count_nonzero(
            (np.abs(delta) > 0) & building_mask[r0:r1, c0:c1].astype(bool)
        ))
    _log(stats)
    return result, stats


def _log(stats: dict) -> None:
    logger.info(
        f"Pitch pads: {stats['levelled']} of {stats['considered']} pitches and tracks "
        f"levelled (largest cut {stats['max_cut_m']:.2f} m, largest fill "
        f"{stats['max_fill_m']:.2f} m, {stats['changed_vertices']} vertices); "
        f"{stats['too_steep']} too steep, {stats['too_large']} too large, "
        f"{stats['skipped_sport']} not a flat-ground sport, {stats['blocked']} on kept ground"
        f" ({stats['near_road']} too close to a road)"
    )


def level_site_pads_step(
    elevation: np.ndarray,
    land_use_features: Optional[dict],
    buildings: Optional[list],
    transformer,
    metadata: dict,
    cell_size_m: float,
    road_features: Optional[dict],
    water_mask_union: Optional[np.ndarray],
    street_bed: Optional[np.ndarray],
    job=None,
    prepared=None,
) -> tuple[np.ndarray, Optional[dict]]:
    """The heightmap step's call: the kept ground built as the buildings
    step builds it (``heightmap_generator._seat_buildings_step``), then
    ``level_site_pads``. ``prepared`` (``prepared_ground.PreparedGround``):
    the petrol stations and bus stops, whose levelled ground is kept too
    (#795). ``(elevation, None)`` when there is nothing to
    level or the step cannot run; a failure is logged and leaves the
    terrain as it was."""
    if not pad_candidates(land_use_features):
        return elevation, None
    if transformer is None or not metadata.get("warped_to_terrain"):
        return elevation, None
    try:
        from scipy import ndimage

        from services.building_pads import building_ground_masks
        from services.heightmap_generator import _built_roads_mask, terrain_raster_bounds
        from services.prepared_ground import levelled_mask

        keep = None
        if water_mask_union is not None and water_mask_union.any():
            keep = ndimage.binary_dilation(water_mask_union, iterations=4)
        level = levelled_mask(prepared, elevation.shape, cell_size_m)
        if level is not None:
            keep = level if keep is None else (keep | level)
        bbox = terrain_raster_bounds(metadata, transformer)
        # Every built road (#712, owner 2026-12-20), as the buildings step
        # keeps it: over its built width and half a metre more each side.
        roads = None
        if bbox and road_features and road_features.get("features"):
            roads = _built_roads_mask(road_features, elevation.shape, bbox, cell_size_m)
        if street_bed is not None and street_bed.shape == elevation.shape and street_bed.any():
            roads = street_bed if roads is None else (roads | street_bed)
        ground = building_ground_masks(buildings, transformer, elevation.shape, cell_size_m)
        building_mask = ground[1] if ground is not None else None
        result, stats = level_site_pads(
            elevation, land_use_features, transformer, cell_size_m,
            keep_mask=keep, building_mask=building_mask, road_mask=roads,
        )
    except Exception:  # noqa: BLE001 - a failed step must not fail the job
        logger.warning("Levelling the ground under pitches failed", exc_info=True)
        if job:
            job.add_log(
                "The ground under sports pitches could not be levelled; "
                "the heightmap is left as it was",
                "warning",
            )
        return elevation, None
    if job and stats["levelled"]:
        job.add_log(
            f"Levelled the ground under {stats['levelled']} of {stats['considered']} "
            f"sports pitches and tracks (largest cut {stats['max_cut_m']:.1f} m, "
            f"largest fill {stats['max_fill_m']:.1f} m)"
        )
    return result, stats
