"""Buildings give way to built roads (#726).

A building's prefab is chosen by its category and the size of its footprint
(``config.buildings.select_building_prefab``), and a prefab can be much
larger than the footprint it stands for: the large-stock barn
``Hayloft_E_01`` is 24.9 x 18.7 m, and a 26.5 x 10.5 m outbuilding gets it.
Placed on the footprint's centre, its box reached 8 m past the mapped wall
and stood on the service way beside it (SW_023 on SE_59N_15E): the road
bed keeps off a building's ground (#309), the pad gives way to the road
(#712), and the bend of the road was left on the hillside under the barn,
up to 0.95 m above the road's edge.

Built roads come first (owner, 2026-12-20). So a building whose placed box
covers more of a road's centre line than its mapped footprint does, by more
than ``BUILDING_ROAD_GIVE_WAY_M``, is skipped, as a building standing in
water is (#622), before the road bed and the pads. Only what the prefab adds
counts: where the mapped footprint itself crosses the line (a passage under
a house, a footprint drawn over a track, a corner clipped by the way beside
it), the map says that much of the building is there. And only a farm,
outbuilding or industrial building gives way
(``BUILDING_ROAD_GIVE_WAY_CATEGORIES``): a town's houses and shops stand at
the street's edge and are kept.
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)


def _on_ground(feature: dict) -> bool:
    """A way built on the ground: not a bridge, not a tunnel (as the pads'
    road mask, ``heightmap_generator._built_roads_mask``)."""
    props = feature.get("properties") or {}
    return all(str(props.get(key) or "no").lower() in ("no", "false", "0")
               for key in ("bridge", "tunnel"))


def _parts(geometry: dict) -> list:
    kind = (geometry or {}).get("type")
    coords = (geometry or {}).get("coordinates") or []
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return list(coords)
    return []


def _local_lines(road_features: Optional[dict], transformer, projected: bool = False) -> list:
    """The centre lines of the roads built on the ground, in terrain metres.
    ``projected``: the features are in the terrain's CRS
    (``project_features_to_terrain``, as ``generate_heightmap`` holds them),
    not WGS84."""
    import numpy as np
    from shapely.geometry import LineString

    origin_x, origin_z = transformer.terrain_bounds_projected[:2] if projected else (0.0, 0.0)
    lines = []
    for feature in (road_features or {}).get("features") or ():
        if not _on_ground(feature):
            continue
        for part in _parts(feature.get("geometry") or {}):
            if len(part) < 2:
                continue
            arr = np.asarray([p[:2] for p in part], dtype=float)
            if projected:
                xs, zs = arr[:, 0] - origin_x, arr[:, 1] - origin_z
            else:
                xs, zs = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
            line = LineString(list(zip(np.asarray(xs).tolist(), np.asarray(zs).tolist())))
            if line.length > 0:
                lines.append(line)
    return lines


def _local_footprint(building: dict, transformer):
    """The mapped footprint in terrain metres, or ``None``."""
    import numpy as np
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union

    geometry = building.get("geometry") or {}
    if geometry.get("type") not in ("Polygon", "MultiPolygon"):
        return None
    try:
        geom = shape(geometry)
    except Exception:  # noqa: BLE001 - a broken footprint is simply not known
        return None
    out = []
    for polygon in (list(geom.geoms) if hasattr(geom, "geoms") else [geom]):
        arr = np.asarray(polygon.exterior.coords, dtype=float)
        if len(arr) < 4:
            continue
        xs, zs = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        local = Polygon(list(zip(np.asarray(xs).tolist(), np.asarray(zs).tolist())))
        if not local.is_valid:
            local = local.buffer(0)
        if local.area > 0:
            out.append(local)
    return unary_union(out) if out else None


def skip_buildings_on_roads(
    buildings: Optional[list[dict]],
    road_features: Optional[dict],
    transformer,
    projected: bool = False,
    give_way_m: Optional[float] = None,
    categories: Optional[frozenset] = None,
) -> dict:
    """Remove from ``buildings`` (in place) every building whose placed box
    (``building_overlap.placed_box``) covers more of the centre line of a
    road built on the ground than its mapped footprint does, by more than
    ``give_way_m`` (default ``BUILDING_ROAD_GIVE_WAY_M``), when its
    ``prefab_category`` is one of ``categories`` (default
    ``BUILDING_ROAD_GIVE_WAY_CATEGORIES``). Returns the counts.

    A building without a measured prefab, a usable centre or a footprint is
    kept: there is nothing to tell its prefab from its footprint by.
    ``projected``: ``road_features`` are in the terrain's CRS, not WGS84."""
    from shapely.strtree import STRtree

    from config.buildings import BUILDING_ROAD_GIVE_WAY_CATEGORIES, BUILDING_ROAD_GIVE_WAY_M
    from services.building_overlap import placed_box

    if give_way_m is None:
        give_way_m = BUILDING_ROAD_GIVE_WAY_M
    if categories is None:
        categories = BUILDING_ROAD_GIVE_WAY_CATEGORIES

    stats = {
        "considered": len(buildings or ()),
        "dropped": 0,
        "give_way_m": give_way_m,
        "dropped_by_type": {},
        "dropped_by_prefab": {},
    }
    if not buildings or transformer is None:
        return stats
    lines = _local_lines(road_features, transformer, projected)
    if not lines:
        return stats
    tree = STRtree(lines)

    dropped: list[int] = []
    for i, building in enumerate(buildings):
        if building.get("prefab_category") not in categories or building.get("off_roads"):
            continue        # off_roads: settled by services.houses_off_roads (#843)
        box = placed_box(building, transformer)
        if box is None:
            continue
        hits = [lines[k] for k in tree.query(box, predicate="intersects")]
        if not hits:
            continue
        footprint = _local_footprint(building, transformer)
        if footprint is None:
            continue
        extra = max(
            line.intersection(box).length - line.intersection(footprint).length
            for line in hits
        )
        if extra > give_way_m:
            dropped.append(i)
            centre = box.centroid
            logger.info(
                "Building %s (%s, %s) skipped: its prefab's box covers %.1f m more of a "
                "road than its footprint, at (%.1f, %.1f)",
                building.get("osm_id"), building.get("building_type"),
                str(building.get("enfusion_prefab") or "").rsplit("/", 1)[-1],
                extra, centre.x, centre.y,
            )
    if not dropped:
        return stats
    gone = set(dropped)
    stats["dropped"] = len(dropped)
    stats["dropped_by_type"] = dict(Counter(
        str(buildings[i].get("building_type") or "yes") for i in dropped))
    stats["dropped_by_prefab"] = dict(Counter(
        str(buildings[i].get("enfusion_prefab") or "").rsplit("/", 1)[-1] for i in dropped))
    buildings[:] = [b for k, b in enumerate(buildings) if k not in gone]
    return stats
