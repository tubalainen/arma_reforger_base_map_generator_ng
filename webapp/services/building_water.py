"""
Buildings that would stand in water (issue #622).

Every footprint becomes one whole catalogue prefab, and nothing looked at the
water: on the owner's SE_59N_15E a garage stood to its roof in a pond, one to
its knees in a river area and one across a stream. The prefab's box is often
fatter than the footprint it stands for (a 7.0 x 8.2 m garage on a 10.4 x
2.4 m footprint), and the water as written reaches past the mapped shoreline
(a lake's ring, a stream's carved channel), so a footprint that is dry on the
map is no proof that the building is.

Two rules (owner, 2026-12-19):

* **A building with more than ``BUILDING_WATER_MAX_SHARE`` (5 %) of its
  placed box on ground below the water is skipped**, real boathouses
  included. Wet is measured, not predicted: a point of the box is wet where
  it lies inside water as the water layer writes it (a lake's or a flat
  river area's ring, the ribbon of a stream, river or canal at its written
  width) *and* the ground there is lower than that water. A building inside
  an outline on ground above the water stays. One addition (owner,
  2026-12-19): for a building whose box is within ``BUILDING_LAKE_REACH_M``
  (3 m) of a lake's ring, ground under the box below that lake's level is
  wet outside the ring too. A lake's surface does not end at a bank where
  its outlet leaves, and a garage on the slope there had its steps in the
  pond at 1 % wet. A building at a mapped dam is left out of this: it
  stands below its lake by right. So the test runs in the
  heightmap step, after the water is carved and levelled and before the
  road bed and the pads: a skipped building gets no pad, yard, garden or
  fence.
* **A large building on a stream is kept, and the stream is dry under it**
  (``stream_gap_mask``): a footprint of ``BUILDING_STREAM_GAP_MIN_AREA_M2``
  or more is not given up for a stream line drawn through it. The stream is
  not carved and gets no water inside the building's box and
  ``stream_water_half_width_m`` round it. Such a building can still be more
  than 5 % wet from a lake or a river, and then goes like any other.

The overlap pass (#310) runs earlier, so a building that goes here may have
evicted a dry neighbour there. The pass hands over whom it evicted and by
whom (``overlap_evicted``), and a building evicted by one that goes for
water is put back, when it is itself dry and stands clear of every building
that is kept.

The box is the overlap pass's (``building_overlap.placed_box``): the measured
prefab box at the written yaw, joined with the base game's fallback box for
an object-pack house.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Iterable, Optional

import numpy as np

from config.buildings import (
    BUILDING_LAKE_REACH_M,
    BUILDING_OVERLAP_MAX_SHARE,
    BUILDING_STREAM_GAP_MIN_AREA_M2,
    BUILDING_WATER_MAX_SHARE,
)

logger = logging.getLogger(__name__)

# As the water layer writes them (``_generate_water_layer``).
_STANDING_TYPES = ("lake", "pond", "reservoir", "water")
# The box is read every this many metres.
_SAMPLE_M = 0.5
# What a ring's closing adds counts as a tongue from this size (``grown_ring``).
_TONGUE_MIN_AREA_M2 = 1.0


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


def grown_ring(shape, buffer_m: float, close_m: float = 0.0):
    """``shape`` (a shapely polygon in terrain metres) grown ``buffer_m``
    outward with a mitre join, as a standing water's ring is written.

    ``close_m`` (#622, ``LAKE_RING_CLOSE_M``): what a closing by that much
    adds is added, so a tongue of not-water less than twice ``close_m`` wide
    between two stretches of the ring is inside it. Only those tongues: the
    rest of the ring is the plain one, vertex for vertex.
    """
    from shapely.ops import unary_union

    plain = shape.buffer(buffer_m, join_style=2)
    if close_m <= 0 or plain.is_empty:
        return plain
    closed = shape.buffer(buffer_m + close_m, join_style=2).buffer(-close_m, join_style=2)
    added = closed.difference(plain)
    # Every corner leaves a speck where the two buffers round differently,
    # and a blunt notch a fraction of a square metre: no tongue.
    tongues = [
        g for g in getattr(added, "geoms", [added])
        if g.geom_type == "Polygon" and g.area >= _TONGUE_MIN_AREA_M2
    ]
    if not tongues:
        return plain
    return unary_union([plain, *tongues])


def written_rings(water_features: Optional[dict], transformer, cell_size_m: float) -> dict:
    """The rings of the standing water as the water layer writes them, in
    terrain metres: ``{"lake": [...], "river_area": [...]}`` (shapely
    polygons; islands stay land). A lake's ring lies ``lake_ring_buffer_m``
    outside its source shoreline, closed by ``LAKE_RING_CLOSE_M``; a river
    area's a cell and ``RIVER_AREA_RING_BUFFER_M``."""
    from shapely.ops import unary_union

    from config.lakes import LAKE_RING_CLOSE_M, lake_ring_buffer_m
    from config.rivers import RIVER_AREA_RING_BUFFER_M
    from services.heightmap_generator import FLOWING_AREA_TYPES

    cell = float(cell_size_m)
    standing, areas = [], []
    for feature in (water_features or {}).get("features") or []:
        geometry = feature.get("geometry") or {}
        water_type = (feature.get("properties") or {}).get("water_type", "")
        if geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            if water_type in _STANDING_TYPES:
                standing.extend(_local_polygons(geometry, transformer))
            elif water_type in FLOWING_AREA_TYPES:
                areas.extend(_local_polygons(geometry, transformer))
        except Exception:  # noqa: BLE001 - one broken outline hides no other
            continue

    def rings(polygons, buffer_m, close_m=0.0):
        # Unioned first, as the layer's rings are (#93): two lakes that touch
        # are one water. ``grown_ring``, as ``_buffer_local_ring`` draws it.
        if not polygons:
            return []
        # Each water closed on its own, as the layer closes each ring: two
        # ponds a few metres apart get no bridge of water between them.
        merged = unary_union(polygons)
        grown = unary_union([
            grown_ring(g, buffer_m, close_m) for g in getattr(merged, "geoms", [merged])
        ])
        return [g for g in getattr(grown, "geoms", [grown]) if not g.is_empty]

    return {
        "lake": rings(standing, lake_ring_buffer_m(cell), LAKE_RING_CLOSE_M),
        "river_area": rings(areas, RIVER_AREA_RING_BUFFER_M + cell),
    }


class WrittenWater:
    """The water of a map as it will be written, with its levels, for
    asking how much of a box is under it.

    ``elevation``: the heightmap after the water is carved and levelled
    (row 0 north). ``lake_level`` / ``river_area_level``: the heightmap
    step's per-vertex levels (NaN elsewhere). ``stretches``: the wet
    stretches of the flowing lines (``river_water.plan_river_water`` on the
    same heightmap)."""

    def __init__(
        self, elevation, transformer, cell_size_m: float,
        water_features: Optional[dict] = None,
        lake_level=None, river_area_level=None,
        stretches: Optional[Iterable] = None,
    ):
        from shapely.strtree import STRtree

        from config.lakes import LAKE_RING_CLOSE_M, lake_ring_buffer_m
        from config.rivers import RIVER_AREA_RING_BUFFER_M
        from services.river_water import stretch_ribbon

        self.elevation = np.asarray(elevation, dtype=np.float64)
        self.h, self.w = self.elevation.shape
        width_m, depth_m = transformer.terrain_size_m
        self.sx = float(width_m) / (self.w - 1)
        self.sz = float(depth_m) / (self.h - 1)
        cell = float(cell_size_m)

        # The level a ring's water stands at: the nearest levelled vertex,
        # no further off than the ring lies outside its water.
        self.level = None
        # A lake's own levelled vertices, for the level of one ring.
        self._lake_level = (
            np.asarray(lake_level, dtype=np.float64)
            if lake_level is not None and np.shape(lake_level) == self.elevation.shape else None
        )
        self._ring_levels: dict[int, float] = {}
        rings = written_rings(water_features, transformer, cell)
        self.rings = rings["lake"] + rings["river_area"]
        self.ring_kinds = ["lake"] * len(rings["lake"]) + ["river_area"] * len(rings["river_area"])
        finite = np.zeros(self.elevation.shape, dtype=bool)
        levels = np.full(self.elevation.shape, np.nan)
        for raster in (river_area_level, lake_level):      # a lake's level wins
            if raster is not None and np.shape(raster) == self.elevation.shape:
                here = np.isfinite(raster)
                levels[here] = np.asarray(raster, dtype=np.float64)[here]
                finite |= here
        if self.rings and finite.any():
            # A closed tongue of a lake's ring lies that much further in.
            reach = max(
                lake_ring_buffer_m(cell) + LAKE_RING_CLOSE_M,
                RIVER_AREA_RING_BUFFER_M + cell,
            ) + cell
            # The nearest levelled vertex is read no further off than
            # ``reach``, so it is looked for that far and a cell more, tile
            # by tile (services.utils.tiles.edt_tiles: the distance and the
            # nearest vertex are the whole map's wherever they are nearer
            # than that, ties included) and not in one transform of the
            # whole map with four rasters of its own (10 s of a 16 km map).
            from services.utils.tiles import edt_tiles

            field = np.full(self.elevation.shape, np.nan)

            def nearest_level(rows, cols, dist, ir, ic):
                if ir is None:
                    return
                part = levels[ir, ic]
                part[dist * cell > reach] = np.nan
                field[rows, cols] = part

            edt_tiles(finite, reach / cell + 1.0, nearest_level, invert=True, indices=True)
            self.level = field
        else:
            self.rings, self.ring_kinds = [], []
        self._ring_tree = STRtree(self.rings) if self.rings else None

        self.ribbons = []
        for st in stretches or ():
            if len(st.points) < 2:
                continue
            try:
                poly = stretch_ribbon(st)
            except Exception:  # noqa: BLE001 - one broken stretch hides no other
                continue
            if poly.is_empty:
                continue
            pts = np.asarray(st.points, dtype=np.float64)
            self.ribbons.append((poly, pts[:, [0, 2]], pts[:, 1]))
        self._ribbon_tree = STRtree([r[0] for r in self.ribbons]) if self.ribbons else None

    def any(self) -> bool:
        return bool(self.rings or self.ribbons)

    def _ground(self, x, z):
        from services.utils.terrain_surface import sample_surface

        return sample_surface(self.elevation, x / self.sx, (self.h - 1) - z / self.sz)

    def ring_level(self, i: int) -> float:
        """The level of lake ring ``i``: the median of the lake's levelled
        vertices inside it (NaN for a ring with no levelled vertex of its
        own)."""
        import shapely

        if i in self._ring_levels:
            return self._ring_levels[i]
        level = float("nan")
        if self._lake_level is not None:
            x0, z0, x1, z1 = self.rings[i].bounds
            c0, c1 = max(int(np.floor(x0 / self.sx)), 0), min(int(np.ceil(x1 / self.sx)), self.w - 1)
            r0 = max(int(np.floor((self.h - 1) - z1 / self.sz)), 0)
            r1 = min(int(np.ceil((self.h - 1) - z0 / self.sz)), self.h - 1)
            if c1 >= c0 and r1 >= r0:
                window = self._lake_level[r0:r1 + 1, c0:c1 + 1]
                rr, cc = np.nonzero(np.isfinite(window))
                if len(rr):
                    inside = shapely.contains_xy(
                        self.rings[i], (cc + c0) * self.sx, ((self.h - 1) - (rr + r0)) * self.sz,
                    )
                    if inside.any():
                        level = float(np.median(window[rr[inside], cc[inside]]))
        self._ring_levels[i] = level
        return level

    def wet_share(self, box, lake_reach_m: float = 0.0) -> tuple[float, str]:
        """``(share, kind)``: the part of ``box`` on ground below the water,
        and the kind of water that takes most of it ("lake", "river_area",
        "ribbon"; "" when dry).

        ``lake_reach_m``: a lake whose ring is within this distance of
        ``box`` also wets the ground of the box below its level outside
        its ring (0: inside the written water only)."""
        import shapely

        if box is None or box.area <= 0 or not self.any():
            return 0.0, ""
        near_lakes = []
        if lake_reach_m > 0 and self._ring_tree is not None:
            for i in self._ring_tree.query(box.buffer(lake_reach_m)):
                i = int(i)
                if (
                    self.ring_kinds[i] == "lake"
                    and self.rings[i].distance(box) <= lake_reach_m
                    and np.isfinite(self.ring_level(i))
                ):
                    near_lakes.append(i)
        rings = (
            [int(i) for i in self._ring_tree.query(box) if self.rings[int(i)].intersects(box)]
            if self._ring_tree is not None else []
        )
        ribbons = (
            [int(i) for i in self._ribbon_tree.query(box) if self.ribbons[int(i)][0].intersects(box)]
            if self._ribbon_tree is not None else []
        )
        if not rings and not ribbons and not near_lakes:
            return 0.0, ""
        x0, z0, x1, z1 = box.bounds
        gx, gz = np.meshgrid(
            np.arange(x0 + _SAMPLE_M / 2, x1, _SAMPLE_M), np.arange(z0 + _SAMPLE_M / 2, z1, _SAMPLE_M),
        )
        gx, gz = gx.ravel(), gz.ravel()
        inside = shapely.contains_xy(box, gx, gz)
        gx, gz = gx[inside], gz[inside]
        if not len(gx):
            return 0.0, ""
        ground = self._ground(gx, gz)
        wet = np.zeros(len(gx), dtype=bool)
        by_kind: Counter = Counter()
        if rings:
            rows = np.clip(np.rint((self.h - 1) - gz / self.sz).astype(np.intp), 0, self.h - 1)
            cols = np.clip(np.rint(gx / self.sx).astype(np.intp), 0, self.w - 1)
            level = self.level[rows, cols]
            below = np.isfinite(level) & (ground < level)
            for i in rings:
                here = below & shapely.contains_xy(self.rings[i], gx, gz) & ~wet
                by_kind[self.ring_kinds[i]] += int(here.sum())
                wet |= here
        for i in near_lakes:
            # Below the lake's level beside its ring: its surface has no
            # bank to end at there.
            here = (ground < self.ring_level(i)) & ~wet
            by_kind["lake"] += int(here.sum())
            wet |= here
        for i in ribbons:
            poly, xy, y = self.ribbons[i]
            in_ribbon = shapely.contains_xy(poly, gx, gz)
            if not in_ribbon.any():
                continue
            idx = np.flatnonzero(in_ribbon)
            d2 = (gx[idx, None] - xy[None, :, 0]) ** 2 + (gz[idx, None] - xy[None, :, 1]) ** 2
            surface = y[np.argmin(d2, axis=1)]
            here = np.zeros(len(gx), dtype=bool)
            here[idx] = ground[idx] < surface
            here &= ~wet
            by_kind["ribbon"] += int(here.sum())
            wet |= here
        if not wet.any():
            return 0.0, ""
        return float(wet.mean()), by_kind.most_common(1)[0][0]


def _log_one(what: str, building: dict, box, share: float, kind: str) -> None:
    centre = box.centroid
    logger.info(
        f"Buildings in water: {what} {building.get('building_type') or 'yes'} at "
        f"({centre.x:.1f}, {centre.y:.1f}), footprint "
        f"{float(building.get('footprint_area_m2') or 0.0):.0f} m2, "
        f"{share:.1%} wet{f' ({kind})' if kind else ''}"
    )


def skip_wet_buildings(
    buildings: Optional[list[dict]],
    water: WrittenWater,
    transformer,
    evicted: Optional[list] = None,
    max_share: float = BUILDING_WATER_MAX_SHARE,
    dams: Optional[list] = None,
    lake_reach_m: float = BUILDING_LAKE_REACH_M,
) -> dict:
    """Remove from ``buildings`` (in place) every building with more than
    ``max_share`` of its placed box on ground below the water, and put back
    the buildings the overlap pass dropped for one of them. Returns the
    counts.

    ``evicted``: the overlap pass's ``(building, evicted_by)`` pairs. A
    building is put back when the one that evicted it goes here, it is not
    wet itself, and its box stands clear of every kept building's (the
    overlap pass's own share).

    ``lake_reach_m``: see ``WrittenWater.wet_share``. ``dams``: the mapped
    dams in terrain metres (``local_dams``); a building whose box is within
    ``DAM_POWER_BUILDING_CLEAR_M`` of one is measured inside the written
    water only, not against the level of the lake above it. A building without a measured prefab or a
    usable centre is kept: it has no box to test."""
    from shapely.strtree import STRtree

    from config.dams import DAM_POWER_BUILDING_CLEAR_M
    from services.building_overlap import _precedence, placed_box

    stats = {
        "considered": len(buildings or ()),
        "dropped": 0,
        "max_share": max_share,
        "dropped_by_type": {},
        "dropped_by_water": {},
        "readmitted": 0,
    }
    if not buildings or transformer is None or water is None or not water.any():
        return stats

    dam_tree = STRtree(dams) if dams else None

    def measure(box) -> tuple[float, str]:
        reach = lake_reach_m
        if dam_tree is not None and len(dam_tree.query(box, predicate="dwithin", distance=DAM_POWER_BUILDING_CLEAR_M)):
            reach = 0.0
        return water.wet_share(box, reach)

    boxes = [placed_box(building, transformer) for building in buildings]
    dropped: dict[int, str] = {}
    for i, box in enumerate(boxes):
        if box is None:
            continue
        share, kind = measure(box)
        if share > max_share:
            dropped[i] = kind
            _log_one("skipped", buildings[i], box, share, kind)
    if not dropped:
        return stats

    gone = {id(buildings[i]) for i in dropped}
    by_type = Counter(str(buildings[i].get("building_type") or "yes") for i in dropped)
    by_water = Counter(dropped.values())
    kept_boxes = [b for k, b in enumerate(boxes) if k not in dropped and b is not None]
    buildings[:] = [b for k, b in enumerate(buildings) if k not in dropped]

    # The dry neighbours a wet building pushed off the map.
    back = sorted(
        (b for b, by in evicted or () if id(by) in gone and id(b) not in gone),
        key=_precedence,
    )
    if back:
        tree = STRtree(kept_boxes) if kept_boxes else None
        added: list = []
        for building in back:
            box = placed_box(building, transformer)
            if box is None or measure(box)[0] > max_share:
                continue
            near = [kept_boxes[int(i)] for i in tree.query(box)] if tree is not None else []
            if any(
                box.intersection(other).area
                > BUILDING_OVERLAP_MAX_SHARE * min(box.area, other.area)
                for other in near + added
            ):
                continue
            buildings.append(building)
            added.append(box)
            _log_one("put back", building, box, measure(box)[0], "")
        stats["readmitted"] = len(added)

    stats["dropped"] = len(dropped)
    stats["dropped_by_type"] = dict(by_type.most_common())
    stats["dropped_by_water"] = dict(by_water.most_common())
    logger.info(
        f"Buildings: skipped {len(dropped)} of {stats['considered']} whose prefab "
        f"would stand more than {max_share:.0%} in water (#622); by water "
        f"{dict(by_water)}, by type {dict(by_type.most_common(5))}; "
        f"{stats['readmitted']} neighbour(s) they had evicted put back"
    )
    return stats


def local_dams(dam_features: Optional[dict], transformer) -> list:
    """The mapped dams (a WGS84 FeatureCollection of lines and polygons) as
    shapely geometries in terrain metres."""
    from shapely.geometry import LineString

    out = []
    for feature in (dam_features or {}).get("features") or []:
        geometry = feature.get("geometry") or {}
        try:
            if geometry.get("type") == "LineString":
                arr = np.asarray([(p[0], p[1]) for p in geometry.get("coordinates") or []], dtype=np.float64)
                if len(arr) >= 2:
                    x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
                    out.append(LineString(np.column_stack([x, z])))
            else:
                out.extend(_local_polygons(geometry, transformer))
        except Exception:  # noqa: BLE001 - one broken dam exempts no building
            continue
    return out


def stream_gap_mask(
    buildings: Optional[list[dict]], transformer, shape: tuple[int, int], cell_size_m: float,
) -> Optional[np.ndarray]:
    """Where a stream is neither carved nor given water (#622, owner): the
    placed box of every building whose footprint is
    ``BUILDING_STREAM_GAP_MIN_AREA_M2`` or more, and
    ``stream_water_half_width_m`` round it, as a bool raster of ``shape``
    (row 0 north). ``None`` without such a building."""
    import shapely

    from services.building_overlap import placed_box
    from services.river_water import stream_water_half_width_m

    if not buildings or transformer is None:
        return None
    h, w = shape
    width_m, depth_m = transformer.terrain_size_m
    sx, sz = float(width_m) / (w - 1), float(depth_m) / (h - 1)
    margin = stream_water_half_width_m(cell_size_m)
    mask = None
    for building in buildings:
        if float(building.get("footprint_area_m2") or 0.0) < BUILDING_STREAM_GAP_MIN_AREA_M2:
            continue
        box = placed_box(building, transformer)
        if box is None:
            continue
        zone = box.buffer(margin)
        x0, z0, x1, z1 = zone.bounds
        c0, c1 = max(int(np.floor(x0 / sx)), 0), min(int(np.ceil(x1 / sx)), w - 1)
        r0 = max(int(np.floor((h - 1) - z1 / sz)), 0)
        r1 = min(int(np.ceil((h - 1) - z0 / sz)), h - 1)
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        inside = shapely.contains_xy(zone, cc * sx, ((h - 1) - rr) * sz)
        if not inside.any():
            continue
        if mask is None:
            mask = np.zeros((h, w), dtype=bool)
        mask[r0:r1 + 1, c0:c1 + 1] |= inside
    return mask
