"""
Buildings whose prefabs would stand inside each other (issue #310).

Every OSM footprint becomes one whole catalogue prefab. Where OSM maps a
terrace one unit at a time, or a house and its attached garage as two
buildings, each gets a detached house and they overlap: measured on a French
coastal town, 59 % of the placed boxes overlapped another by more than 2 %
of their area, 30 % by more than a quarter. Most of those pairs (1 160 of
1 340) are footprints that touch; the rest are houses set closer together
than their prefabs are wide.

This pass keeps the buildings in an order of precedence and skips one whose
box would overlap an already kept one by more than
``config.buildings.BUILDING_OVERLAP_MAX_SHARE`` of the smaller box. The
kept buildings are not changed at all: same prefab, same place, same yaw.
That keeps the plot levelling of #309 out of it: the pass runs before the
heightmap, so pads are only cut for buildings that are placed, and a
building's ground is worked out exactly as it was.

The box is the one the layer places (``building_pads.place_building``), the
measured prefab box turned by the written yaw and centred on the footprint
centroid. For an object-pack house the levelling may later replace by the
base game's building (``building_pads.base_fallback``), it is the union of
both boxes, so neither outcome can stand inside a neighbour.

Decided by the user on 2026-12-08: 2 %, so no visible overlap remains.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

from config.buildings import BUILDING_OVERLAP_MAX_SHARE

logger = logging.getLogger(__name__)

# `building=*` values that say nothing about the building. A building with a
# real type or a name is kept before one of these.
_UNTYPED = frozenset({"yes", "roof", "service", "construction", ""})
# Outbuildings (#397: every Swedish shed and garage is typed by Lantmäteriet)
# come after every other typed building: a garage must not push the house it
# stands next to off the map because its footprint is larger.
_SECONDARY = frozenset({"outbuilding", "shed", "garage", "garages", "carport", "farm_auxiliary"})


def _precedence(building: dict) -> tuple:
    """Sort key: tagged or named first (outbuildings last among them), then
    the larger OSM footprint, then the OSM id, so a map is the same every
    run."""
    kind = str(building.get("building_type") or "")
    untyped = kind in _UNTYPED and not building.get("name")
    secondary = kind in _SECONDARY
    area = building.get("footprint_area_m2") or 0.0
    return (untyped, secondary, -float(area), str(building.get("osm_id") or ""))


def placed_box(building: dict, transformer):
    """The box ``building`` may come to stand in, as a shapely polygon in
    terrain metres, or ``None`` when it has no measured prefab or no usable
    centre: the measured prefab box as the layer places it
    (``building_pads.place_building``), joined with the base game's box for
    an object-pack house the levelling may replace
    (``building_pads.base_fallback``)."""
    from shapely.geometry import Polygon

    from services.building_pads import base_fallback, place_building

    placed = place_building(building, transformer)
    corners = placed.corners() if placed is not None else None
    box = Polygon(corners) if corners else None
    fallback = base_fallback(building) if box is not None else None
    if fallback is not None:
        swapped = dict(building, enfusion_prefab=fallback[0], rotation_deg=fallback[1])
        other = place_building(swapped, transformer)
        other_corners = other.corners() if other is not None else None
        if other_corners:
            box = box.union(Polygon(other_corners))
    return box if box is not None and box.area > 0 else None


def resolve_building_overlaps(
    buildings: Optional[list[dict]],
    transformer,
    max_share: float = BUILDING_OVERLAP_MAX_SHARE,
    evicted_out: Optional[list] = None,
) -> dict:
    """Remove from ``buildings`` (in place) every building whose box would
    overlap an already kept one by more than ``max_share`` of the smaller
    of the two boxes. Returns the counts.

    A building without a measured prefab or a usable centre is kept as it
    is: it has no box to compare, and what happens to it is decided where
    it is written.

    ``evicted_out`` (#622), when given, gets one ``(building, evicted_by)``
    pair per building dropped: the kept building it stood inside. A
    building that later goes for standing in water gives its neighbour
    back (``building_water.skip_wet_buildings``).
    """
    from shapely.strtree import STRtree

    stats = {
        "considered": len(buildings or ()),
        "dropped": 0,
        "max_share": max_share,
        "dropped_by_type": {},
    }
    if not buildings or transformer is None:
        return stats

    boxes = [placed_box(building, transformer) for building in buildings]

    indexed = [i for i, box in enumerate(boxes) if box is not None]
    tree = STRtree([boxes[i] for i in indexed])
    kept = [False] * len(buildings)
    dropped: set[int] = set()
    evicted_by: dict[int, int] = {}
    for i in sorted(range(len(buildings)), key=lambda k: _precedence(buildings[k])):
        box = boxes[i]
        if box is None:
            kept[i] = True
            continue
        for hit in tree.query(box):
            j = indexed[int(hit)]
            if j == i or not kept[j]:
                continue
            other = boxes[j]
            shared = box.intersection(other).area
            if shared > max_share * min(box.area, other.area):
                dropped.add(i)
                evicted_by[i] = j
                break
        else:
            kept[i] = True

    if dropped:
        by_type = Counter(
            str(buildings[i].get("building_type") or "yes") for i in dropped
        )
        if evicted_out is not None:
            evicted_out.extend((buildings[i], buildings[j]) for i, j in evicted_by.items())
        buildings[:] = [b for k, b in enumerate(buildings) if k not in dropped]
        stats["dropped"] = len(dropped)
        stats["dropped_by_type"] = dict(by_type.most_common())
        logger.info(
            f"Buildings: skipped {len(dropped)} of {stats['considered']} whose "
            f"prefab would stand more than {max_share:.0%} inside another "
            f"building's (#310); by type {dict(by_type.most_common(5))}"
        )
    return stats
