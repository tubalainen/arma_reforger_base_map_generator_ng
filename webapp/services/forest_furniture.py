"""Hunting gear, forest furniture and timber stacks (forest decoration, phase 2).

Placed by rule, written by the web app into ``forest_furniture.layer``:

* deer stands (``DeerStand_01``) in the forest edge that faces open land,
  facing it, plus every OSM ``amenity=hunting_stand`` on the terrain;
* feed racks near the stands, beside a forest track, in a small clearing;
* anthills in coniferous forest;
* bark-beetle traps beside forest tracks through spruce forest;
* timber stacks (virkesupplag) at the dead ends and junctions of forest
  tracks, composed of vanilla wood-pile pieces the way Everon and Arland
  compose theirs.

Pure geometry and numpy, like the stones: the project generator hands over
the forests, the open land, the written roads, the clear ground, the ground
heights and a seed, and gets back the objects and the ground each one keeps
clear. The generator appends that ground to its clear ground, so the trees
and stones planted after keep off every object (no planter change).

Heights follow the probe (config.forest_furniture): the deer stand carries
RELATIVE_Y (coords Y 0 stands it on the ground); every other prefab is
written at an absolute height. Every piece stands upright except the loose
logs beside a timber stack: they lie tilted along the ground, as vanilla's
do (#535).
"""

from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.forest_furniture import (
    ANTHILL_FOREST_TYPES,
    ANTHILL_MAX_RISE_M,
    ANTHILL_MIN_SPACING_M,
    ANTHILL_TREE_MARGIN_M,
    ANTHILLS_PER_HA,
    BEETLE_TRAP_EDGE_M,
    BEETLE_TRAP_FOREST_TYPES,
    BEETLE_TRAP_TRACK_M_PER_TRAP,
    BEETLE_TRAP_TREE_MARGIN_M,
    DEER_STAND_EDGE_STEP_M,
    DEER_STAND_FACING_JITTER_DEG,
    DEER_STAND_HA_PER_STAND,
    DEER_STAND_INSIDE_M,
    DEER_STAND_MAX_RISE_M,
    DEER_STAND_MIN_SPACING_M,
    DEER_STAND_OPEN_DEPTH_M,
    DEER_STAND_ROAD_M,
    DEER_STAND_TREE_MARGIN_M,
    DEER_STAND_YAW_TO_OPEN,
    FEED_RACK_02_SHARE,
    FEED_RACK_INSIDE_M,
    FEED_RACK_MAX_RISE_M,
    FEED_RACK_MIN_SPACING_M,
    FEED_RACK_STAND_M,
    FEED_RACK_TRACK_M,
    FEED_RACK_TREE_MARGIN_M,
    FEED_RACKS_PER_STAND,
    FURNITURE_MAX_OBJECTS,
    FURNITURE_PREFABS,
    TIMBER_01_END_PITCH_M,
    TIMBER_01_LOOSE_GAP_M,
    TIMBER_01_LOOSE_LOGS,
    TIMBER_01_LOOSE_YAW_DEG,
    TIMBER_01_MIDDLE,
    TIMBER_01_PITCH_JITTER_M,
    TIMBER_01_PITCH_M,
    TIMBER_01_TIER_SHARE,
    TIMBER_01_TIER_Y_M,
    TIMBER_02_HALF,
    TIMBER_02_PITCH_M,
    TIMBER_STACK_DEAD_END_GAP_M,
    TIMBER_STACK_EDGE_M,
    TIMBER_STACK_FIREWOOD_SHARE,
    TIMBER_STACK_MAX_RISE_M,
    TIMBER_STACK_MAX_SLOPE,
    TIMBER_STACK_MIN_SPACING_M,
    TIMBER_STACK_TRACK_M_PER_STACK,
    TIMBER_STACK_TREE_MARGIN_M,
    FurniturePrefab,
)
from services.forest_decor import lay_on_ground

logger = logging.getLogger(__name__)

KINDS = ("deer_stand", "feed_rack", "anthill", "beetle_trap", "timber_stack")

# Highway types that are not a road for a deer stand's "near a road" rule.
_NOT_ROADS = frozenset({"path", "footway", "cycleway", "bridleway", "steps", "pedestrian"})
# A forest track: a track, or an unpaved service or minor road, mostly in
# the forest.
_TRACK_ALWAYS = frozenset({"track"})
_TRACK_IF_UNPAVED = frozenset({"service", "unclassified"})
_PAVED = frozenset({"asphalt", "paved", "concrete", "concrete:plates", "paving_stones", "sett",
                    "chipseal"})
_TRACK_FOREST_SHARE = 0.5
_TRACK_FOREST_REACH_M = 20.0
_TAKEN_BATCH = 128      # placements between rebuilds of the taken-footprint index
_FOREST_TYPES = frozenset({"coniferous", "deciduous", "mixed"})


def _end_meets_another(tree, parts, line, x: float, z: float) -> int:
    """1 when a road other than ``line`` comes within
    TIMBER_STACK_DEAD_END_GAP_M of the end (x, z), else 0 (#739: from the
    index ``tree`` over ``parts``)."""
    from shapely.geometry import Point

    if tree is None:
        return 0
    hits = tree.query(Point(x, z), predicate="dwithin", distance=TIMBER_STACK_DEAD_END_GAP_M)
    return int(any(not parts[i].equals(line) for i in hits))


@dataclass(frozen=True)

class Road:
    """A written road: centre line in terrain metres, half its built width,
    its highway type and surface."""
    coords: tuple
    half_width_m: float
    highway: str = ""
    surface: str = ""


@dataclass
class Placed:
    """One entity of the layer. ``y`` is absolute unless the prefab carries
    RELATIVE_Y, then it is the height above the ground."""
    key: str
    kind: str
    x: float
    y: float
    z: float
    yaw: float
    group: int = -1            # a timber stack's pieces share one number
    source: str = "rule"       # "rule" or "osm"
    pitch: float = 0.0         # Enfusion angles x and z; only a loose log
    roll: float = 0.0          # lies tilted (with the ground, #535)


@dataclass
class FurniturePlan:
    objects: list[Placed] = field(default_factory=list)
    # Ground the trees and stones keep off (shapely, terrain metres).
    footprints: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        """Objects per kind; a timber stack counts once."""
        out: dict[str, int] = {k: 0 for k in KINDS}
        stacks = set()
        for o in self.objects:
            if o.kind == "timber_stack":
                stacks.add(o.group)
            else:
                out[o.kind] += 1
        out["timber_stack"] = len(stacks)
        return out

    def prefab_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for o in self.objects:
            out[o.key] = out.get(o.key, 0) + 1
        return dict(sorted(out.items()))


def furniture_seed(map_name: str) -> int:
    return zlib.crc32(f"forest-furniture|{map_name}".encode("utf-8"))


def is_forest_track(road: Road) -> bool:
    """A track, or an unpaved service or minor road (by its tags only; the
    share in the forest is checked by the planner). An ``unclassified``
    road without a surface tag counts (rural gravel roads are mostly
    untagged); a ``service`` road needs an explicit unpaved surface, as an
    untagged one is as often a driveway or a yard."""
    if road.highway in _TRACK_ALWAYS:
        return True
    surface = road.surface or ""
    if road.highway == "service" and not surface:
        return False
    return road.highway in _TRACK_IF_UNPAVED and surface not in _PAVED


# --- Geometry helpers ---------------------------------------------------------

def _wrap(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def bearing(dx: float, dz: float) -> float:
    """Compass bearing of a direction in terrain metres (0 along +Z, 90
    along +X): Enfusion's yaw of local +Z."""
    return math.degrees(math.atan2(dx, dz))


def local_to_world(cx: float, cz: float, yaw: float, lx, lz):
    """Terrain coordinates of local offsets ``(lx, lz)`` of an entity at
    ``(cx, cz)`` turned by ``yaw``: local +Z goes to (sin, cos), local +X
    to (cos, -sin)."""
    a = math.radians(yaw)
    s, c = math.sin(a), math.cos(a)
    lx = np.asarray(lx, dtype=np.float64)
    lz = np.asarray(lz, dtype=np.float64)
    return cx + lx * c + lz * s, cz - lx * s + lz * c


def box_corners(prefab: FurniturePrefab, cx: float, cz: float, yaw: float,
                grow_m: float = 0.0) -> np.ndarray:
    """The footprint box's corners (and centre), grown by ``grow_m``, in
    terrain metres: shape (5, 2)."""
    lx = np.array([prefab.min_x - grow_m, prefab.max_x + grow_m, prefab.max_x + grow_m,
                   prefab.min_x - grow_m, (prefab.min_x + prefab.max_x) / 2])
    lz = np.array([prefab.min_z - grow_m, prefab.min_z - grow_m, prefab.max_z + grow_m,
                   prefab.max_z + grow_m, (prefab.min_z + prefab.max_z) / 2])
    x, z = local_to_world(cx, cz, yaw, lx, lz)
    return np.column_stack([x, z])


def box_polygon(prefab: FurniturePrefab, cx: float, cz: float, yaw: float,
                grow_m: float = 0.0):
    from shapely.geometry import Polygon

    return Polygon(box_corners(prefab, cx, cz, yaw, grow_m)[:4])


def _sample_box(prefab: FurniturePrefab, cx: float, cz: float, yaw: float) -> np.ndarray:
    """Corners, edge middles and centre of the footprint: where the ground
    is read."""
    xs = np.array([prefab.min_x, 0.0, prefab.max_x])
    zs = np.array([prefab.min_z, 0.0, prefab.max_z])
    gx, gz = np.meshgrid(xs, zs)
    x, z = local_to_world(cx, cz, yaw, gx.ravel(), gz.ravel())
    return np.column_stack([x, z])


def ground_y(prefab: FurniturePrefab, heights, cx: float, cz: float, yaw: float
             ) -> tuple[Optional[float], float]:
    """``(y, rise)``: the height to write for an absolute-Y prefab at the
    spot (its origin on the ground, lowered so no corner of its box floats),
    and how much the ground under the box rises. ``(None, inf)`` off the
    terrain."""
    pts = _sample_box(prefab, cx, cz, yaw)
    h = heights.at(pts[:, 0], pts[:, 1])
    origin = heights.at(np.array([cx]), np.array([cz]))[0]
    if not np.all(np.isfinite(h)) or not np.isfinite(origin):
        return None, math.inf
    lowest = float(np.min(h))
    rise = float(np.max(h) - lowest)
    # The box bottom (mins Y below the origin) may not hang over the lowest
    # ground: lower the origin to it when the ground falls away.
    y = min(float(origin), lowest + max(0.0, -prefab.min_y))
    return y, rise


# --- The planner --------------------------------------------------------------

@dataclass
class FurnitureInputs:
    width_m: float
    depth_m: float
    heights: object                       # forest_planter.TerrainHeights
    forests: Sequence = ()                # (polygon, forest type) in terrain metres
    open_land: Sequence = ()              # polygons: fields, meadows, mires, clear ground
    roads: Sequence[Road] = ()
    clear: Sequence = ()                  # shapely: roads, buildings, water, railways...
    water_beds: object = None             # forest_planter.GroundMask or None
    ditches: object = None                # forest_planter.GroundMask or None
    osm_stands: Sequence = ()             # (x, z)
    seed: int = 0
    inset_m: float = 2.0
    max_objects: int = FURNITURE_MAX_OBJECTS


class _Planner:
    def __init__(self, inp: FurnitureInputs):
        import shapely
        from shapely import STRtree
        from shapely.geometry import LineString, MultiLineString, box

        self.inp = inp
        self.rng = np.random.default_rng(inp.seed & 0xFFFFFFFF)
        self.plan = FurniturePlan()
        self.stats: dict = {}
        self.terrain = box(inp.inset_m, inp.inset_m, inp.width_m - inp.inset_m,
                           inp.depth_m - inp.inset_m)
        clear = [g for g in inp.clear if g is not None and not g.is_empty]
        self.clear_tree = STRtree(clear) if clear else None
        self.clear = clear
        self.taken: list = []                 # footprints of placed objects
        self.taken_tree = None
        self._taken_indexed = 0               # taken[:n] are in taken_tree

        def union(geoms):
            geoms = [g if shapely.is_valid(g) else shapely.make_valid(g)
                     for g in geoms if g is not None and not g.is_empty]
            polys = []
            for g in geoms:
                for part in getattr(g, "geoms", [g]):
                    if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty:
                        polys.append(part)
            if not polys:
                return None
            out = shapely.union_all(polys).intersection(self.terrain)
            return None if out.is_empty else out

        by_type: dict[str, list] = {}
        for geom, ftype in inp.forests:
            if ftype in _FOREST_TYPES:
                by_type.setdefault(ftype, []).append(geom)
        self.forest_by_type = {t: union(g) for t, g in by_type.items()}
        self.forest = union([g for g in self.forest_by_type.values() if g is not None])
        opened = union(inp.open_land)
        if opened is not None and self.forest is not None:
            opened = opened.difference(self.forest)
            opened = None if opened.is_empty else opened
        self.open = opened
        for g in (self.forest, self.open, *self.forest_by_type.values()):
            if g is not None:
                shapely.prepare(g)

        lines = [LineString(r.coords) for r in inp.roads
                 if len(r.coords) >= 2 and r.highway not in _NOT_ROADS]
        self.roads_all = MultiLineString(lines) if lines else None
        # Forest tracks, whole, with their half width.
        self.tracks: list[tuple[LineString, float]] = []
        near_forest = (self.forest.buffer(_TRACK_FOREST_REACH_M)
                       if self.forest is not None else None)
        if near_forest is not None:
            shapely.prepare(near_forest)
        self.near_forest = near_forest
        self.track_length_m = 0.0
        self.track_length_by_type: dict[str, float] = {}
        for r in inp.roads:
            if len(r.coords) < 2 or not is_forest_track(r) or near_forest is None:
                continue
            line = LineString(r.coords)
            if line.length <= 0:
                continue
            inside = line.intersection(near_forest).length
            if inside < _TRACK_FOREST_SHARE * line.length:
                continue
            self.tracks.append((line, r.half_width_m))
            self.track_length_m += inside
        for ftype, geom in self.forest_by_type.items():
            if geom is None:
                continue
            reach = geom.buffer(_TRACK_FOREST_REACH_M)
            self.track_length_by_type[ftype] = float(sum(
                line.intersection(reach).length for line, _ in self.tracks))
        self.stats["forest_track_km"] = round(self.track_length_m / 1000.0, 2)
        self.stats["forest_ha"] = round((self.forest.area if self.forest else 0.0) / 1e4, 1)
        self.stats["open_land_ha"] = round((self.open.area if self.open else 0.0) / 1e4, 1)

    # -- shared tests -----------------------------------------------------------

    def _taken_hits(self, geom) -> bool:
        """``geom`` touches an object already placed. The tree is rebuilt
        once per _TAKEN_BATCH placements and the short unindexed tail is
        scanned, so thousands of anthills do not rebuild it per placement."""
        from shapely import STRtree

        tail = len(self.taken) - self._taken_indexed
        if tail > _TAKEN_BATCH:
            self.taken_tree = STRtree(self.taken)
            self._taken_indexed = len(self.taken)
            tail = 0
        if self.taken_tree is not None and len(self.taken_tree.query(geom, predicate="intersects")):
            return True
        return any(g.intersects(geom) for g in self.taken[self._taken_indexed:])

    def free(self, geom) -> bool:
        """``geom`` is on the terrain and touches no clear ground and no
        object already placed."""
        if not self.terrain.contains(geom):
            return False
        if self.clear_tree is not None and len(self.clear_tree.query(geom, predicate="intersects")):
            return False
        return not self._taken_hits(geom)

    def wet(self, pts: np.ndarray) -> bool:
        for mask in (self.inp.water_beds, self.inp.ditches):
            if mask is not None and bool(np.any(mask.on(pts[:, 0], pts[:, 1]))):
                return True
        return False

    def take(self, footprint, clearing) -> None:
        self.taken.append(footprint)
        self.plan.footprints.append(clearing)

    def place_single(self, key: str, kind: str, x: float, z: float, yaw: float,
                     max_rise: float, tree_margin: float, source: str = "rule",
                     clear_min_r: float = 0.0) -> bool:
        """Place one prefab when its spot is free, dry and level enough."""
        from shapely.geometry import Point

        prefab = FURNITURE_PREFABS[key]
        foot = box_polygon(prefab, x, z, yaw, 0.3)
        if not self.free(foot):
            self.stats[f"{kind}_blocked"] = self.stats.get(f"{kind}_blocked", 0) + 1
            return False
        if self.wet(_sample_box(prefab, x, z, yaw)):
            self.stats[f"{kind}_wet"] = self.stats.get(f"{kind}_wet", 0) + 1
            return False
        y, rise = ground_y(prefab, self.inp.heights, x, z, yaw)
        if y is None or rise > max_rise:
            self.stats[f"{kind}_steep"] = self.stats.get(f"{kind}_steep", 0) + 1
            return False
        if prefab.relative_y:
            y = 0.0
        clearing = box_polygon(prefab, x, z, yaw, tree_margin)
        if clear_min_r > 0:
            clearing = clearing.union(Point(x, z).buffer(clear_min_r, quad_segs=4))
        self.plan.objects.append(Placed(key, kind, x, y, z, _wrap(yaw), source=source))
        self.take(foot, clearing)
        return True

    # -- deer stands ------------------------------------------------------------

    def _edge_candidates(self) -> tuple[np.ndarray, np.ndarray]:
        """``(points, inward normals)`` every DEER_STAND_EDGE_STEP_M along the
        forest outline where open land lies in front, at least
        DEER_STAND_OPEN_DEPTH_M deep."""
        import shapely

        pts, normals = [], []
        rings = []
        for poly in getattr(self.forest, "geoms", [self.forest]):
            rings.append(poly.exterior)
            rings.extend(poly.interiors)
        for ring in rings:
            length = ring.length
            if length < 3 * DEER_STAND_EDGE_STEP_M:
                continue
            d = np.arange(DEER_STAND_EDGE_STEP_M / 2, length, DEER_STAND_EDGE_STEP_M)
            p = shapely.get_coordinates(shapely.line_interpolate_point(ring, d))
            a = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.maximum(d - 2, 0)))
            b = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.minimum(d + 2, length)))
            t = b - a
            n = np.linalg.norm(t, axis=1)
            ok = n > 1e-6
            t[ok] /= n[ok, None]
            normal = np.column_stack([-t[:, 1], t[:, 0]])
            # Turn each normal into the forest.
            probe = p + normal * 3.0
            inside = shapely.contains_xy(self.forest, probe[:, 0], probe[:, 1])
            normal[~inside] *= -1.0
            pts.append(p[ok])
            normals.append(normal[ok])
        if not pts:
            return np.zeros((0, 2)), np.zeros((0, 2))
        p = np.concatenate(pts)
        n = np.concatenate(normals)
        keep = np.ones(len(p), dtype=bool)
        for depth in (8.0, DEER_STAND_OPEN_DEPTH_M / 2, DEER_STAND_OPEN_DEPTH_M):
            q = p - n * depth
            keep &= shapely.contains_xy(self.open, q[:, 0], q[:, 1])
        return p[keep], n[keep]

    def _open_touching_ha(self) -> float:
        reach = self.open.buffer(DEER_STAND_EDGE_STEP_M)
        area = 0.0
        for poly in getattr(self.forest, "geoms", [self.forest]):
            if poly.intersects(reach):
                area += poly.area
        return area / 1e4

    def deer_stands(self) -> list[tuple[float, float]]:
        import shapely

        stands: list[tuple[float, float]] = []
        # OSM first: real stands, placed where mapped.
        osm_in = 0
        for x, z in self.inp.osm_stands:
            if not self.terrain.contains(shapely.Point(x, z)):
                continue
            osm_in += 1
            yaw = float(self.rng.uniform(-180, 180))
            if self.open is not None:
                from shapely.ops import nearest_points

                here = shapely.Point(x, z)
                target = nearest_points(here, self.open)[1]
                dx, dz = target.x - x, target.y - z
                if 0 < math.hypot(dx, dz) <= 200.0:
                    yaw = bearing(dx, dz) + DEER_STAND_YAW_TO_OPEN
            if self.place_single("DeerStand_01", "deer_stand", x, z, yaw,
                                 DEER_STAND_MAX_RISE_M * 1.5, DEER_STAND_TREE_MARGIN_M,
                                 source="osm"):
                stands.append((x, z))
        self.stats["deer_stand_osm_on_map"] = osm_in
        self.stats["deer_stand_osm_placed"] = len(stands)
        if self.forest is None or self.open is None:
            self.stats["deer_stand_target"] = 0
            return stands
        ha = self._open_touching_ha()
        expected = ha / DEER_STAND_HA_PER_STAND
        target = int(math.floor(expected) + (self.rng.random() < expected % 1.0))
        self.stats["deer_stand_forest_ha"] = round(ha, 1)
        self.stats["deer_stand_target"] = target
        if target <= 0:
            return stands
        p, n = self._edge_candidates()
        self.stats["deer_stand_edge_spots"] = int(len(p))
        if not len(p):
            return stands
        depth = self.rng.uniform(*DEER_STAND_INSIDE_M, len(p))
        jitter = self.rng.uniform(-DEER_STAND_FACING_JITTER_DEG, DEER_STAND_FACING_JITTER_DEG, len(p))
        c = p + n * depth[:, None]
        ok = shapely.contains_xy(self.forest, c[:, 0], c[:, 1])
        # Still DEER_STAND_INSIDE_M[0] inside: not out at another edge.
        edge_d = shapely.distance(shapely.points(c), self.forest.boundary)
        ok &= edge_d >= DEER_STAND_INSIDE_M[0] - 0.5
        if self.roads_all is not None:
            road_d = shapely.distance(shapely.points(c), self.roads_all)
            ok &= (road_d >= DEER_STAND_ROAD_M[0]) & (road_d <= DEER_STAND_ROAD_M[1])
        else:
            ok[:] = False
        idx = np.flatnonzero(ok)
        self.stats["deer_stand_candidates"] = int(idx.size)
        rule = 0
        for i in self.rng.permutation(idx):
            if rule >= target:
                break
            x, z = float(c[i, 0]), float(c[i, 1])
            if any(math.hypot(x - sx, z - sz) < DEER_STAND_MIN_SPACING_M for sx, sz in stands):
                continue
            # n points into the forest; the open ground lies along -n.
            yaw = bearing(-n[i, 0], -n[i, 1]) + DEER_STAND_YAW_TO_OPEN + jitter[i]
            if self.place_single("DeerStand_01", "deer_stand", x, z, yaw,
                                 DEER_STAND_MAX_RISE_M, DEER_STAND_TREE_MARGIN_M):
                stands.append((x, z))
                rule += 1
        self.stats["deer_stand_rule_placed"] = rule
        return stands

    # -- feed racks -------------------------------------------------------------

    def _track_samples(self, step_m: float, lines=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(points, unit tangents, half widths)`` every ``step_m`` along
        the forest tracks."""
        import shapely

        pts, tans, halves = [], [], []
        for line, half in (lines if lines is not None else self.tracks):
            length = line.length
            if length < 1.0:
                continue
            d = np.arange(step_m / 2, length, step_m)
            if not d.size:
                continue
            p = shapely.get_coordinates(shapely.line_interpolate_point(line, d))
            a = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(d - 2, 0)))
            b = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(d + 2, length)))
            t = b - a
            nrm = np.linalg.norm(t, axis=1)
            good = nrm > 1e-6
            pts.append(p[good])
            tans.append(t[good] / nrm[good, None])
            halves.append(np.full(int(good.sum()), half))
        if not pts:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        return np.concatenate(pts), np.concatenate(tans), np.concatenate(halves)

    def feed_racks(self, stands: list[tuple[float, float]]) -> None:
        import shapely

        placed: list[tuple[float, float]] = []
        self.stats["feed_rack_no_spot"] = 0
        if not stands or self.forest is None or not self.tracks:
            self.stats["feed_rack_no_track"] = len(stands) if not self.tracks else 0
            return
        p, t, _ = self._track_samples(15.0)
        if not len(p):
            return
        side = self.rng.choice([-1.0, 1.0], len(p))
        off = self.rng.uniform(*FEED_RACK_TRACK_M, len(p))
        normal = np.column_stack([-t[:, 1], t[:, 0]]) * side[:, None]
        c = p + normal * off[:, None]
        ok = shapely.contains_xy(self.forest, c[:, 0], c[:, 1])
        edge_d = np.full(len(c), -1.0)
        edge_d[ok] = shapely.distance(shapely.points(c[ok]), self.forest.boundary)
        ok &= (edge_d >= FEED_RACK_INSIDE_M[0]) & (edge_d <= FEED_RACK_INSIDE_M[1])
        if self.roads_all is not None:
            # Off every road by the track minimum, not only its own track.
            road_d = np.full(len(c), np.inf)
            road_d[ok] = shapely.distance(shapely.points(c[ok]), self.roads_all)
            ok &= road_d >= FEED_RACK_TRACK_M[0]
        # No closer than the minimum to any stand, its own or another.
        st = np.asarray(stands, dtype=np.float64)
        nearest = np.min(np.hypot(c[:, None, 0] - st[None, :, 0], c[:, None, 1] - st[None, :, 1]),
                         axis=1)
        ok &= nearest >= FEED_RACK_STAND_M[0]
        c = c[ok]
        yaw = self.rng.uniform(-180, 180, len(c))
        self.stats["feed_rack_candidates"] = int(len(c))
        for sx, sz in stands:
            if self.rng.random() >= FEED_RACKS_PER_STAND:
                continue
            d = np.hypot(c[:, 0] - sx, c[:, 1] - sz)
            pool = np.flatnonzero((d >= FEED_RACK_STAND_M[0]) & (d <= FEED_RACK_STAND_M[1]))
            done = False
            for i in self.rng.permutation(pool)[:40]:
                x, z = float(c[i, 0]), float(c[i, 1])
                if any(math.hypot(x - rx, z - rz) < FEED_RACK_MIN_SPACING_M for rx, rz in placed):
                    continue
                key = "FeedRack_02" if self.rng.random() < FEED_RACK_02_SHARE else "FeedRack_01"
                if self.place_single(key, "feed_rack", x, z, float(yaw[i]), FEED_RACK_MAX_RISE_M,
                                     FEED_RACK_TREE_MARGIN_M,
                                     clear_min_r=FEED_RACK_TREE_MARGIN_M):
                    placed.append((x, z))
                    done = True
                    break
            if not done:
                self.stats["feed_rack_no_spot"] += 1

    # -- anthills ---------------------------------------------------------------

    def anthills(self, budget: int) -> None:
        import shapely
        from scipy.spatial import cKDTree

        geoms = [self.forest_by_type.get(t) for t in ANTHILL_FOREST_TYPES]
        geoms = [g for g in geoms if g is not None]
        if not geoms or ANTHILLS_PER_HA <= 0 or budget <= 0:
            self.stats["anthill_target"] = 0
            return
        area = shapely.union_all(geoms)
        shapely.prepare(area)
        expected = ANTHILLS_PER_HA * area.area / 1e4
        self.stats["anthill_target"] = int(round(expected))
        minx, minz, maxx, maxz = area.bounds
        n = int(self.rng.poisson(ANTHILLS_PER_HA * (maxx - minx) * (maxz - minz) / 1e4))
        x = self.rng.uniform(minx, maxx, n)
        z = self.rng.uniform(minz, maxz, n)
        yaw = self.rng.uniform(-180, 180, n)
        keep = shapely.contains_xy(area, x, z)
        x, z, yaw = x[keep], z[keep], yaw[keep]
        if len(x) > 1:
            pairs = cKDTree(np.column_stack([x, z])).query_pairs(ANTHILL_MIN_SPACING_M,
                                                                 output_type="ndarray")
            drop = np.zeros(len(x), dtype=bool)
            if pairs.size:
                drop[np.max(pairs, axis=1)] = True
            x, z, yaw = x[~drop], z[~drop], yaw[~drop]
        if len(x) > budget:
            self.stats["anthill_thinned_from"] = int(len(x))
            pick = np.sort(self.rng.choice(len(x), budget, replace=False))
            x, z, yaw = x[pick], z[pick], yaw[pick]
        for i in range(len(x)):
            self.place_single("Anthill_01", "anthill", float(x[i]), float(z[i]), float(yaw[i]),
                              ANTHILL_MAX_RISE_M, ANTHILL_TREE_MARGIN_M)

    # -- bark-beetle traps ------------------------------------------------------

    def beetle_traps(self) -> None:
        import shapely

        geoms = [self.forest_by_type.get(t) for t in BEETLE_TRAP_FOREST_TYPES]
        geoms = [g for g in geoms if g is not None]
        if not geoms or not self.tracks:
            self.stats["beetle_trap_target"] = 0
            return
        area = shapely.union_all(geoms)
        shapely.prepare(area)
        length = sum(self.track_length_by_type.get(t, 0.0) for t in BEETLE_TRAP_FOREST_TYPES)
        target = int(self.rng.poisson(length / BEETLE_TRAP_TRACK_M_PER_TRAP)) if length > 0 else 0
        self.stats["beetle_trap_target"] = target
        if target <= 0:
            return
        p, t, half = self._track_samples(10.0)
        side = self.rng.choice([-1.0, 1.0], len(p))
        off = half + self.rng.uniform(*BEETLE_TRAP_EDGE_M, len(p))
        c = p + np.column_stack([-t[:, 1], t[:, 0]]) * (side * off)[:, None]
        ok = shapely.contains_xy(area, c[:, 0], c[:, 1])
        idx = np.flatnonzero(ok)
        placed: list[tuple[float, float]] = []
        for i in self.rng.permutation(idx):
            if len(placed) >= target:
                break
            x, z = float(c[i, 0]), float(c[i, 1])
            if any(math.hypot(x - px, z - pz) < 300.0 for px, pz in placed):
                continue
            # Facing the track.
            yaw = bearing(p[i, 0] - x, p[i, 1] - z)
            if self.place_single("BarkBeetleTrap_E_01", "beetle_trap", x, z, yaw, 0.6,
                                 BEETLE_TRAP_TREE_MARGIN_M):
                placed.append((x, z))

    # -- timber stacks ----------------------------------------------------------

    def _stack_sites(self) -> list[tuple[str, float, float, float, float, float]]:
        """``(kind, x, z, tx, tz, half width)``: spots on a forest track,
        with the track's direction there: its dead ends, its junctions, then
        spots along it (turnouts). Each group shuffled."""
        import shapely
        from shapely.geometry import Point

        others = self.roads_all
        # #739: the roads near an end from an index; testing every road on
        # the map at every track end was tracks x roads.
        other_parts = list(getattr(others, "geoms", [others])) if others is not None else []
        other_tree = shapely.STRtree(other_parts) if other_parts else None
        dead, joints = [], []
        for line, half in self.tracks:
            coords = np.asarray(line.coords)
            for end, sign in ((0, 1.0), (-1, -1.0)):
                x, z = coords[end]
                if not (TIMBER_STACK_DEAD_END_GAP_M * 2 < x < self.inp.width_m - TIMBER_STACK_DEAD_END_GAP_M * 2
                        and TIMBER_STACK_DEAD_END_GAP_M * 2 < z < self.inp.depth_m - TIMBER_STACK_DEAD_END_GAP_M * 2):
                    continue                          # cut at the terrain's edge
                length = line.length
                s = float(self.rng.uniform(12.0, 40.0))
                if s >= length:
                    continue
                at = s if sign > 0 else length - s
                p = shapely.get_coordinates(line.interpolate(at))[0]
                a = shapely.get_coordinates(line.interpolate(max(at - 2, 0)))[0]
                b = shapely.get_coordinates(line.interpolate(min(at + 2, length)))[0]
                t = b - a
                nt = float(np.hypot(*t))
                if nt < 1e-6:
                    continue
                t /= nt
                # Other roads near this end (its own line excluded).
                near = _end_meets_another(other_tree, other_parts, line, x, z)
                (joints if near else dead).append(("dead_end" if not near else "junction",
                                                   float(p[0]), float(p[1]), float(t[0]),
                                                   float(t[1]), float(half)))
        p, t, half = self._track_samples(60.0)
        along = [("turnout", float(p[i, 0]), float(p[i, 1]), float(t[i, 0]), float(t[i, 1]),
                  float(half[i])) for i in range(len(p))]
        out = []
        for group in (dead, joints, along):
            order = self.rng.permutation(len(group))
            out.extend(group[i] for i in order)
        return out

    def _compose_stack(self, firewood: bool) -> list[tuple[str, float, float, float, float]]:
        """``(prefab key, local x, local z, local y above the ground, yaw
        offset)`` of one stack, centred on its local X. Local Z is the
        stack's depth."""
        rng = self.rng
        pieces: list[tuple[str, float, float, float, float]] = []
        if firewood:
            half_n = int(rng.integers(TIMBER_02_HALF[0], TIMBER_02_HALF[1] + 1))
            n = 2 * half_n
            xs = (np.arange(n) - (n - 1) / 2) * TIMBER_02_PITCH_M
            for i, x in enumerate(xs):
                left = i < half_n
                if i == 0 or i == n - 1:
                    key = "WoodPile_02_end_A"
                elif i == half_n - 1 or i == half_n:
                    key = "WoodPile_02_end_B"
                else:
                    key = "WoodPile_02_A" if rng.random() < 0.4 else "WoodPile_02_B"
                pieces.append((key, float(x), 0.0, 0.0, 180.0 if left else 0.0))
            return pieces
        middle = int(rng.integers(TIMBER_01_MIDDLE[0], TIMBER_01_MIDDLE[1] + 1))
        step = TIMBER_01_PITCH_M + rng.uniform(-TIMBER_01_PITCH_JITTER_M, TIMBER_01_PITCH_JITTER_M,
                                               middle)
        xs = np.concatenate([[0.0], np.cumsum(step[1:])])
        xs -= xs.mean()
        for x in xs:
            key = "WoodPile_01_A" if rng.random() < 0.55 else "WoodPile_01_B"
            pieces.append((key, float(x), 0.0, 0.0, 0.0 if rng.random() < 0.5 else 180.0))
        end_r = "WoodPile_01_End_A" if rng.random() < 0.6 else "WoodPile_01_End_B"
        end_l = "WoodPile_01_End_A" if rng.random() < 0.6 else "WoodPile_01_End_B"
        pieces.append((end_r, float(xs[-1] + TIMBER_01_END_PITCH_M[end_r]), 0.0, 0.0, 0.0))
        pieces.append((end_l, float(xs[0] - TIMBER_01_END_PITCH_M[end_l]), 0.0, 0.0, 180.0))
        if middle >= 3 and rng.random() < TIMBER_01_TIER_SHARE:
            top = xs[1:-1] if middle >= 4 else xs[:2]
            for x in top:
                pieces.append(("WoodPile_01_A", float(x), 0.0, TIMBER_01_TIER_Y_M,
                               0.0 if rng.random() < 0.5 else 180.0))
            pieces.append(("WoodPile_01_End_A", float(top[-1] + TIMBER_01_END_PITCH_M["WoodPile_01_End_A"]),
                           0.0, TIMBER_01_TIER_Y_M, 0.0))
            pieces.append(("WoodPile_01_End_A", float(top[0] - TIMBER_01_END_PITCH_M["WoodPile_01_End_A"]),
                           0.0, TIMBER_01_TIER_Y_M, 180.0))
        logs = int(rng.integers(TIMBER_01_LOOSE_LOGS[0], TIMBER_01_LOOSE_LOGS[1] + 1))
        if logs:
            end = 1.0 if rng.random() < 0.5 else -1.0
            # Past the end piece's outer side (its box reaches 2.1 m out).
            far = max(p[1] * end for p in pieces) * end + end * 2.2
            for _ in range(logs):
                key = ("WoodLog_01_A", "WoodLog_01_B", "WoodLog_01_C", "WoodLog_01_D")[
                    int(rng.integers(0, 4))]
                x = far + end * rng.uniform(*TIMBER_01_LOOSE_GAP_M)
                pieces.append((key, float(x), float(rng.uniform(-1.5, 1.5)), 0.0,
                               float(rng.uniform(-TIMBER_01_LOOSE_YAW_DEG, TIMBER_01_LOOSE_YAW_DEG))
                               + (0.0 if rng.random() < 0.6 else 180.0)))
        return pieces

    def timber_stacks(self) -> None:
        import shapely
        from shapely.geometry import Polygon

        if not self.tracks:
            self.stats["timber_stack_target"] = 0
            return
        expected = self.track_length_m / TIMBER_STACK_TRACK_M_PER_STACK
        target = int(math.floor(expected) + (self.rng.random() < expected % 1.0))
        self.stats["timber_stack_target"] = target
        if target <= 0:
            return
        sites = self._stack_sites()
        placed: list[tuple[float, float]] = []
        by_site: dict[str, int] = {}
        group = 0
        n_firewood = 0
        for site, px, pz, tx, tz, half in sites:
            if len(placed) >= target:
                break
            if any(math.hypot(px - sx, pz - sz) < TIMBER_STACK_MIN_SPACING_M for sx, sz in placed):
                continue
            # By quota, not by draw: a long stack fails more sites than a
            # short firewood row, so a draw would let the rows take over.
            firewood = (n_firewood + 1) <= TIMBER_STACK_FIREWOOD_SHARE * (len(placed) + 1)
            pieces = self._compose_stack(firewood)
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            nx, nz = -tz * side, tx * side            # away from the track
            depth = max(abs(FURNITURE_PREFABS[k].min_z) for k, *_ in pieces)
            gap = float(self.rng.uniform(*TIMBER_STACK_EDGE_M))
            off = half + gap + depth
            cx, cz = px + nx * off, pz + nz * off
            if self.near_forest is None or not shapely.contains_xy(self.near_forest, cx, cz):
                by_site["not_forest"] = by_site.get("not_forest", 0) + 1
                continue
            # Local X along the track: (cos y, -sin y) = (tx, tz).
            yaw0 = math.degrees(math.atan2(-tz, tx))
            boxes, samples, rows = [], [], []
            for key, lx, lz, ly, dyaw in pieces:
                prefab = FURNITURE_PREFABS[key]
                x, z = local_to_world(cx, cz, yaw0, lx, lz)
                x, z = float(x), float(z)
                yaw = yaw0 + dyaw
                boxes.append(box_polygon(prefab, x, z, yaw, 0.2))
                samples.append(_sample_box(prefab, x, z, yaw))
                rows.append((key, x, z, yaw, ly, prefab))
            foot = shapely.union_all(boxes)
            if not self.free(foot):
                by_site["blocked"] = by_site.get("blocked", 0) + 1
                continue
            pts = np.concatenate(samples)
            if self.wet(pts):
                by_site["wet"] = by_site.get("wet", 0) + 1
                continue
            # Every piece stands upright at its own height, so the ground
            # under each piece must be level enough; the stack as a whole
            # may follow a gentle slope.
            h = self.inp.heights.at(pts[:, 0], pts[:, 1])
            spread = float(np.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
            if not np.all(np.isfinite(h)) or float(np.ptp(h)) > (
                    TIMBER_STACK_MAX_RISE_M + TIMBER_STACK_MAX_SLOPE * spread):
                by_site["steep"] = by_site.get("steep", 0) + 1
                continue
            objs, rises = [], []
            for key, x, z, yaw, ly, prefab in rows:
                y, rise = ground_y(prefab, self.inp.heights, x, z, yaw)
                rises.append(float(rise))
                if key.startswith("WoodLog") and y is not None:
                    # A loose log lies along the ground, tilted with it, as
                    # vanilla's do. Upright and lowered to its lowest corner
                    # (ground_y), a log down a slope sank by its own height
                    # and the navmesh no longer saw it (#535).
                    laid = lay_on_ground(x, z, yaw, "z", prefab.min_z, prefab.max_z, 1.0,
                                         self.inp.heights)
                    if laid is not None:
                        objs.append(Placed(key, "timber_stack", x, float(laid.y) + ly, z,
                                           _wrap(laid.yaw), group=group,
                                           pitch=float(laid.pitch), roll=float(laid.roll)))
                        continue
                objs.append(Placed(key, "timber_stack", x, float(y) + ly, z, _wrap(yaw),
                                   group=group))
            if max(rises) > TIMBER_STACK_MAX_RISE_M:
                by_site["steep"] = by_site.get("steep", 0) + 1
                continue
            # The landing: from the carriageway's edge to the far side of
            # the stack, along the stack, cleared of trees.
            ext = foot.buffer(TIMBER_STACK_TREE_MARGIN_M)
            near_edge = np.array([px, pz]) + np.array([nx, nz]) * half
            span = max(np.hypot(*(np.array(b.centroid.coords[0]) - np.array([cx, cz])))
                       for b in boxes) + 1.0
            landing = Polygon([
                (near_edge[0] + tx * span, near_edge[1] + tz * span),
                (near_edge[0] - tx * span, near_edge[1] - tz * span),
                (cx - tx * span, cz - tz * span),
                (cx + tx * span, cz + tz * span),
            ])
            self.plan.objects.extend(objs)
            self.take(foot, ext.union(landing))
            placed.append((cx, cz))
            n_firewood += int(firewood)
            by_site[site] = by_site.get(site, 0) + 1
            group += 1
        self.stats["timber_stack_sites"] = dict(sorted(by_site.items()))


def plan_forest_furniture(inp: FurnitureInputs) -> FurniturePlan:
    """Every object of the pass, in a fixed order: deer stands (OSM, then
    by rule), feed racks, timber stacks, bark-beetle traps, anthills (last:
    they fill what the budget leaves)."""
    pl = _Planner(inp)
    stands = pl.deer_stands()
    pl.feed_racks(stands)
    pl.timber_stacks()
    pl.beetle_traps()
    pl.anthills(max(0, inp.max_objects - len(pl.plan.objects)))
    pl.plan.stats = {**pl.stats, "placed": pl.plan.counts()}
    return pl.plan


# --- Inputs from the generator's data ---------------------------------------

def collect_forests(to_local, forest_features: Optional[dict]) -> list[tuple]:
    """``(polygon, forest type)`` of each forest polygon, in terrain metres."""
    from shapely.geometry import shape

    from config.forests import forest_type_from_osm

    out = []
    for feature in (forest_features or {}).get("features", []) or []:
        geometry = feature.get("geometry") or {}
        if geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        props = feature.get("properties") or {}
        if (props.get("type") or "forest") not in ("forest", "wood"):
            continue
        try:
            local = to_local(shape(geometry))
        except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
            logger.warning("Could not read a forest outline for the forest furniture",
                           exc_info=True)
            continue
        if local is not None:
            out.append((local, forest_type_from_osm(props)))
    return out


# Land-use types that are open land in front of a deer stand: fields,
# meadows, pasture, mires, heath and clear ground.
OPEN_LAND_TYPES: frozenset[str] = frozenset({
    "farmland", "meadow", "grassland", "wetland", "heath", "fell", "clearcut",
    "bare_rock", "scree",
})


def collect_open_land(to_local, land_use_features: Optional[dict],
                      field_features: Optional[dict], water_features: Optional[dict]) -> list:
    """The open land a deer stand overlooks, in terrain metres: the
    open land-use types, every Jordbruksverket field, and mires."""
    from shapely.geometry import shape

    out = []

    def add(collection, accept):
        for feature in (collection or {}).get("features", []) or []:
            geometry = feature.get("geometry") or {}
            if geometry.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            if not accept(feature.get("properties") or {}):
                continue
            try:
                local = to_local(shape(geometry))
            except Exception:  # noqa: BLE001
                logger.warning("Could not read an open-land outline", exc_info=True)
                continue
            if local is not None:
                out.append(local)

    add(land_use_features, lambda p: (p.get("type") or "") in OPEN_LAND_TYPES)
    add(field_features, lambda p: True)
    # A mire (wooded ones are forest too, and the forest is cut out of the
    # open land by the planner).
    add(water_features, lambda p: (p.get("water_type") or p.get("type") or "") == "wetland")
    return out


def osm_hunting_stands(transformer, landmark_features: Optional[dict]) -> list[tuple[float, float]]:
    """Every OSM ``amenity=hunting_stand`` point, in terrain metres."""
    feats = [f for f in (landmark_features or {}).get("features", []) or []
             if ((f.get("properties") or {}).get("amenity") or "") == "hunting_stand"
             and (f.get("geometry") or {}).get("type") == "Point"]
    if not feats or transformer is None:
        return []
    lon = np.array([f["geometry"]["coordinates"][0] for f in feats], dtype=np.float64)
    lat = np.array([f["geometry"]["coordinates"][1] for f in feats], dtype=np.float64)
    arrays = getattr(transformer, "wgs84_to_local_arrays", None)
    if arrays is not None:
        xs, zs = arrays(lon, lat)
        return [(float(x), float(z)) for x, z in zip(xs, zs)]
    pts = transformer.transform_points([{"x": float(a), "y": float(b)} for a, b in zip(lon, lat)])
    return [(float(q["x"]), float(q["z"])) for q in pts]


def render_layer(plan: FurniturePlan) -> list[str]:
    """One top-level entity per object. ``coords`` Y is absolute, except
    for a RELATIVE_Y prefab (the deer stand), where it is the height above
    the ground."""
    out: list[str] = []
    for o in plan.objects:
        p = FURNITURE_PREFABS[o.key]
        out.append(
            f'{p.cls} : "{p.reference}" {{\n'
            f" coords {o.x:.3f} {o.y:.3f} {o.z:.3f}\n"
            f" angles {o.pitch:.3f} {o.yaw:.2f} {o.roll:.3f}\n"
            "}"
        )
    return out
