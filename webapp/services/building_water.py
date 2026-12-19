"""
Buildings that would stand in water (issue #622).

Every footprint becomes one whole catalogue prefab, and nothing looked at the
water: on the owner's SE_59N_15E a garage stood to its roof in a pond, one to
its knees in a river area and one across a stream. The prefab's box is often
fatter than the footprint it stands for (a 7.0 x 8.2 m garage on a 10.4 x
2.4 m footprint), and the water as written reaches past the mapped shoreline
(a lake's ring, a stream's carved channel), so a footprint that is dry on the
map is no proof that the building is.

This pass skips a building when more than
``config.buildings.BUILDING_WATER_MAX_SHARE`` of its placed box lies inside
the water's outline as the water layer writes it (owner, 2026-12-19: 5 %,
real boathouses included):

* a lake, pond or reservoir: its ring, ``lake_ring_buffer_m`` out of the
  source shoreline (islands stay land);
* a river drawn as an area: its ring, a cell and
  ``RIVER_AREA_RING_BUFFER_M`` out;
* a stream, river or canal line that gets water (not a ditch, a drain, an
  intermittent or a covered one): a ribbon as wide as its water is written,
  a stream's from the carve's own channel (``stream_water_half_width_m``).

It runs before the overlap pass and before the heightmap, so a skipped
building evicts no neighbour and gets no pad, yard, garden or fence. The
heightmap does not exist yet, so the test is the outline, not "ground below
the level". A ring is never less than the wet ground inside it. A stream's
ribbon is a prediction: its water is written as wide as the carved channel
turns out (7.5 m at the median on SE_59N_15E, 4 to 14 m), along the carved
line. So the pass also takes a building that stands inside an outline on
ground above the water: on SE_59N_15E 13 went, 8 of them more than 5 % wet
as measured on the finished map, a sports hall 4.7 % wet and four sheds dry.

The box is the overlap pass's (``building_overlap.placed_box``): the measured
prefab box at the written yaw, joined with the base game's fallback box for
an object-pack house.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

import numpy as np

from config.buildings import BUILDING_WATER_MAX_SHARE

logger = logging.getLogger(__name__)

# As the water layer writes them (``_generate_water_layer``).
_STANDING_TYPES = ("lake", "pond", "reservoir", "water")


def _local_polygons(geometry: dict, transformer) -> list:
    """The polygons of a WGS84 Polygon / MultiPolygon in terrain metres."""
    from shapely.geometry import Polygon

    coords = (geometry or {}).get("coordinates") or []
    if geometry.get("type") == "Polygon":
        coords = [coords]
    elif geometry.get("type") != "MultiPolygon":
        return []

    def ring(points):
        arr = np.asarray([(p[0], p[1]) for p in points if len(p) >= 2], dtype=np.float64)
        if len(arr) < 3:
            return None
        x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        return np.column_stack([x, z])

    out = []
    for rings in coords:
        if not rings:
            continue
        shell = ring(rings[0])
        if shell is None or len(shell) < 4:
            continue
        holes = [h for h in (ring(r) for r in rings[1:]) if h is not None and len(h) >= 4]
        poly = Polygon(shell, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            out.append(poly)
    return out


def _local_lines(geometry: dict, transformer) -> list:
    from shapely.geometry import LineString

    coords = (geometry or {}).get("coordinates") or []
    if geometry.get("type") == "LineString":
        coords = [coords]
    elif geometry.get("type") != "MultiLineString":
        return []
    out = []
    for part in coords:
        arr = np.asarray([(p[0], p[1]) for p in part if len(p) >= 2], dtype=np.float64)
        if len(arr) < 2:
            continue
        x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        out.append(LineString(np.column_stack([x, z])))
    return out


def written_water(water_features: Optional[dict], transformer, cell_size_m: float) -> dict:
    """The outline of the water as the water layer writes it, in terrain
    metres, by kind: ``{"lake": [...], "river_area": [...], "ribbon": [...]}``
    (shapely polygons). Empty lists without water."""
    from shapely.ops import unary_union

    from config.lakes import lake_ring_buffer_m
    from config.rivers import RIVER_AREA_RING_BUFFER_M, WET_WATER_TYPES
    from services.heightmap_generator import FLOWING_AREA_TYPES, is_intermittent
    from services.river_water import _WIDTH_M, stream_water_half_width_m
    from services.stream_crossings import is_covered

    cell = float(cell_size_m)
    standing, areas, ribbons = [], [], []
    for feature in (water_features or {}).get("features") or []:
        geometry = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        water_type = props.get("water_type", "")
        kind = geometry.get("type")
        try:
            if kind in ("Polygon", "MultiPolygon"):
                if water_type in _STANDING_TYPES:
                    standing.extend(_local_polygons(geometry, transformer))
                elif water_type in FLOWING_AREA_TYPES:
                    areas.extend(_local_polygons(geometry, transformer))
            elif kind in ("LineString", "MultiLineString"):
                if (water_type not in WET_WATER_TYPES or is_intermittent(props)
                        or is_covered(props)):
                    continue
                if water_type == "stream":
                    half = stream_water_half_width_m(cell)
                else:
                    half = _WIDTH_M.get(water_type, 0.0) / 2.0
                if half <= 0:
                    continue
                ribbons.extend(
                    line.buffer(half, cap_style="flat")
                    for line in _local_lines(geometry, transformer)
                )
        except Exception:  # noqa: BLE001 - one broken outline hides no other
            continue

    def rings(polygons, buffer_m):
        # Unioned first, as the layer's rings are (#93): two lakes that touch
        # are one water. A mitre join, as ``_buffer_local_ring`` draws it.
        if not polygons:
            return []
        grown = unary_union(polygons).buffer(buffer_m, join_style=2)
        return [g for g in getattr(grown, "geoms", [grown]) if not g.is_empty]

    return {
        "lake": rings(standing, lake_ring_buffer_m(cell)),
        "river_area": rings(areas, RIVER_AREA_RING_BUFFER_M + cell),
        "ribbon": [r for r in ribbons if not r.is_empty],
    }


def water_share(box, water: dict, trees: Optional[dict] = None) -> tuple[float, str]:
    """``(share, kind)``: the part of ``box`` inside the water of
    ``written_water`` (all kinds together), and the kind that holds most of
    it ("" when dry)."""
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    if box is None or box.area <= 0:
        return 0.0, ""
    hits, by_kind = [], {}
    for kind, shapes in water.items():
        if not shapes:
            continue
        tree = (trees or {}).get(kind) or STRtree(shapes)
        near = [shapes[int(i)] for i in tree.query(box) if shapes[int(i)].intersects(box)]
        if near:
            part = unary_union(near).intersection(box)
            by_kind[kind] = part.area
            hits.append(part)
    if not hits:
        return 0.0, ""
    wet = unary_union(hits).area
    return wet / box.area, max(by_kind, key=by_kind.get)


def skip_buildings_in_water(
    buildings: Optional[list[dict]],
    water_features: Optional[dict],
    transformer,
    cell_size_m: float,
    max_share: float = BUILDING_WATER_MAX_SHARE,
) -> dict:
    """Remove from ``buildings`` (in place) every building with more than
    ``max_share`` of its placed box in water. Returns the counts.

    A building without a measured prefab or a usable centre is kept: it has
    no box to test."""
    from shapely.strtree import STRtree

    from services.building_overlap import placed_box

    stats = {
        "considered": len(buildings or ()),
        "dropped": 0,
        "max_share": max_share,
        "dropped_by_type": {},
        "dropped_by_water": {},
    }
    if not buildings or transformer is None:
        return stats
    water = written_water(water_features, transformer, cell_size_m)
    if not any(water.values()):
        return stats
    trees = {kind: STRtree(shapes) for kind, shapes in water.items() if shapes}

    dropped: dict[int, str] = {}
    for i, building in enumerate(buildings):
        box = placed_box(building, transformer)
        if box is None:
            continue
        share, kind = water_share(box, water, trees)
        if share > max_share:
            dropped[i] = kind
    if dropped:
        by_type = Counter(str(buildings[i].get("building_type") or "yes") for i in dropped)
        by_water = Counter(dropped.values())
        buildings[:] = [b for k, b in enumerate(buildings) if k not in dropped]
        stats["dropped"] = len(dropped)
        stats["dropped_by_type"] = dict(by_type.most_common())
        stats["dropped_by_water"] = dict(by_water.most_common())
        logger.info(
            f"Buildings: skipped {len(dropped)} of {stats['considered']} whose "
            f"prefab would stand more than {max_share:.0%} in water (#622); "
            f"by water {dict(by_water)}, by type {dict(by_type.most_common(5))}"
        )
    return stats
