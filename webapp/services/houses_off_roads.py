"""Houses keep off the roads (issue #843).

A footprint becomes one whole catalogue prefab, and the prefab can be much
larger than the house it stands for. Only its centre was tested against the
roads, so in Mariefred a 24.4 x 19.8 m shop closed a 5 m street wall to wall.

Here the prefab's box, as it is placed, is held against the surface of every
road and path built on the ground (no bridge, no tunnel, no way that is only
painted). It may reach ``EDGE_TOLERANCE_M`` onto one, or as far as the mapped
house does: where the map itself puts the house at or over a road (an archway,
a road drawn along a wall), that much is right. A house that reaches further is

1. moved, by the shortest way that clears every road, other house, water,
   rail bed and petrol station canopy, at most ``MAX_SHIFT_M``;
2. or given a smaller prefab of its own kind, moved if that is needed;
3. or a smaller one of a neighbouring kind (``NEIGHBOUR_KINDS``);
4. or left out when it stands on a car road, and left as it is, to the older
   rules (#726, L12), when it only stands on a footway.

Runs before the heightmap, on the final road lines, so the levelled ground, the
yard, the garden, the fences and the door all follow the house: they are made
from its centre, prefab and yaw. The mapped outline (``geometry``) stays as it
is. Houses in one row (``row_count``) move together and are never swapped.

A pack house the pads cannot level gets the base game's (``building_pads
.base_fallback``), another size again. Where that one would stand on a road, the
house carries a smaller one, or None to stay as it is, as ``road_fallback``.

A villa's garage ramp and front steps stand out from its box where the ground
falls away: ``services.ramps_off_roads`` keeps those off the roads too (#847).

A house that reaches no road is not touched.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
import shapely

from config import houses_off_roads as rules

logger = logging.getLogger(__name__)

FALLBACK_KEY = "road_fallback"
# On a house this step has put clear: "moved" or "swapped". The two older rules
# that drop a house near a road (#726, L12) leave it be. A house left standing
# on a footway has no mark: those rules decide as before, so no lane is closed
# that was open without this step.
SETTLED_KEY = "off_roads"
# Overlaps below this are rounding.
_EPS_AREA_M2 = 0.01
# Added round what a house is moved clear of: the way to WGS84 and back.
_SLACK_M = 0.02
# How far a pack house's base game box can reach past its own.
_FALLBACK_REACH_M = 15.0
# The first, close search for a shift.
_NEAR_M = 2.5


@dataclass(frozen=True)
class _Road:
    line: object        # shapely LineString, terrain metres
    reach: float        # half its built width less the tolerance
    car: bool


# ---------------------------------------------------------------------------
# What is kept clear of
# ---------------------------------------------------------------------------

def built_roads(road_features: Optional[dict], transformer) -> list[_Road]:
    """The roads and paths of the classified network that are built on the
    ground."""
    from services.paths_beside_streams import _line_strings
    from services.road_bed import _built_width_m, _is_structure
    from services.road_processor import paint_only_stubs

    features = (road_features or {}).get("features") or []
    painted = paint_only_stubs(features)
    out = []
    for i, _, pts in _line_strings(features, transformer):
        props = features[i].get("properties") or {}
        if i in painted or _is_structure(props):
            continue
        width = _built_width_m(features[i])
        if not width:
            continue
        # A straight road has a point every few metres; a centimetre is
        # within ``_SLACK_M``.
        line = shapely.LineString(pts).simplify(0.01)
        if line.length > 0:
            out.append(_Road(line, max(width / 2.0 - rules.EDGE_TOLERANCE_M, 0.05),
                             props.get("highway") not in rules.FOOT_WAYS))
    return out


def _waters(water: Optional[dict], transformer) -> list:
    from services.paths_beside_streams import _FLOWING, _line_strings, _polygons
    from services.stream_crossings import is_covered

    features = (water or {}).get("features") or []
    out = _polygons(features, transformer, lambda p: p.get("water_type") != "wetland")
    for i, _, pts in _line_strings(features, transformer):
        props = features[i].get("properties") or {}
        if props.get("water_type") in _FLOWING and not is_covered(props):
            half = (rules.STREAM_HALF_WIDTH_M if props["water_type"] == "stream"
                    else rules.RIVER_HALF_WIDTH_M)
            out.append(shapely.LineString(pts).buffer(half))
    return out


def _canopies(landmarks: Optional[dict], transformer) -> list:
    out = []
    for f in (landmarks or {}).get("features") or []:
        props = f.get("properties") or {}
        ring = props.get("claimed_outline")
        if props.get("kind") == "fuel_canopy" and ring and len(ring) >= 4:
            arr = np.asarray([p[:2] for p in ring], dtype=float)
            out.append(shapely.Polygon(np.column_stack(
                transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1]))).convex_hull)
    return out


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------

def _corners(prefabs, yaws, centres) -> np.ndarray:
    """(n, 4, 2) corners of the measured boxes, as ``building_pads
    .PlacedBuilding.corners``; NaN for an unmeasured prefab."""
    from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, written_yaw_deg

    nan = (math.nan, math.nan)
    half = np.asarray([BUILDING_PREFAB_FOOTPRINT_M.get(p or "") or nan for p in prefabs],
                      dtype=float).reshape(-1, 2) / 2.0
    t = np.radians([written_yaw_deg(y) for y in yaws])
    c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    x = half[:, :1] * np.array([[-1, 1, 1, -1]])
    z = half[:, 1:] * np.array([[-1, -1, 1, 1]])
    return np.stack([x * c + z * s, -x * s + z * c], axis=-1) + np.asarray(centres)[:, None, :]


def _grown_by(pieces: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The shifts that bring ``box`` (k, 2) onto each convex piece of
    ``pieces`` (n, m, 2): the Minkowski sum of the piece and the box turned
    over, as polygons."""
    n, m, _ = pieces.shape
    if not n:
        return np.empty(0, dtype=object)
    sums = pieces[:, :, None, :] - box[None, None, :, :]
    k = m * len(box)
    return shapely.convex_hull(shapely.multipoints(
        sums.reshape(n * k, 2), indices=np.repeat(np.arange(n), k)))


_ROUND = np.array([[math.cos(a), math.sin(a)] for a in np.arange(8) * math.pi / 4])


def _road_pieces(line, reach: float, window) -> np.ndarray:
    """A road's surface near ``window`` (x0, z0, x1, z1) as convex pieces
    (n, 8, 2): a rectangle per segment, square at the road's ends, and an
    octagon at each bend."""
    pts = shapely.get_coordinates(line)
    a, b = pts[:-1], pts[1:]
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    lo, hi = np.minimum(a, b) - reach, np.maximum(a, b) + reach
    near = ((length > 1e-9) & (hi[:, 0] >= window[0]) & (lo[:, 0] <= window[2])
            & (hi[:, 1] >= window[1]) & (lo[:, 1] <= window[3]))
    a, b, d, length = a[near], b[near], d[near], length[near]
    side = np.column_stack([-d[:, 1], d[:, 0]]) / length[:, None] * reach
    quads = np.stack([a + side, b + side, b - side, a - side], axis=1)
    bends = pts[1:-1]
    bends = bends[(bends[:, 0] >= window[0] - reach) & (bends[:, 0] <= window[2] + reach)
                  & (bends[:, 1] >= window[1] - reach) & (bends[:, 1] <= window[3] + reach)]
    rounds = bends[:, None, :] + reach * _ROUND[None]
    return np.concatenate([np.repeat(quads, 2, axis=1), rounds])


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------

class _Town:
    """The map's houses, roads and everything else a moved house keeps clear
    of, in terrain metres."""

    def __init__(self, buildings, roads, transformer, solid, rail_bed, packs, road_features):
        self.buildings = buildings
        self.transformer = transformer
        self.packs = packs
        self.road_features = road_features
        self.roads = roads
        self.road_tree = shapely.STRtree([r.line for r in roads])
        self.max_reach = max((r.reach for r in roads), default=0.0)
        self.solid = solid
        self.solid_tree = shapely.STRtree(solid)
        shapely.prepare(np.asarray(solid, dtype=object))
        self.rail_bed = rail_bed
        self.gone: set[int] = set()
        self.changed: set[int] = set()
        self.centres = np.full((len(buildings), 2), np.nan)
        ok = [i for i, b in enumerate(buildings) if len(b.get("center") or ()) >= 2]
        if ok:
            lonlat = np.asarray([buildings[i]["center"][:2] for i in ok], dtype=float)
            self.centres[ok] = np.column_stack(
                transformer.wgs84_to_local_arrays(lonlat[:, 0], lonlat[:, 1]))
        corners = _corners([b.get("enfusion_prefab") for b in buildings],
                           [b.get("rotation_deg") for b in buildings], self.centres)
        self.mapped = self.centres.copy()
        self.known = np.isfinite(corners).all(axis=(1, 2))
        self.boxes = np.full(len(buildings), None, dtype=object)
        self.boxes[self.known] = shapely.polygons(corners[self.known])
        self.index = np.flatnonzero(self.known)
        self.tree = shapely.STRtree(self.boxes[self.index])
        self._outlines: dict[int, object] = {}
        self._limits: dict[tuple[int, int], float] = {}
        self._room: dict[int, object] = {}
        self.bearings: Optional[dict] = None        # _road_bearing

    # -- roads --------------------------------------------------------------

    def limit(self, i: int, k: int) -> float:
        """How near road ``k``'s centre line house ``i`` may come: its
        surface less the tolerance, or the mapped house's own distance where
        that is nearer (0 where the road runs through it)."""
        if (i, k) not in self._limits:
            from services.building_roads import _local_footprint

            if i not in self._outlines:
                self._outlines[i] = _local_footprint(self.buildings[i], self.transformer)
            outline, road = self._outlines[i], self.roads[k]
            self._limits[i, k] = min(
                road.reach, 0.0 if outline is None else outline.distance(road.line))
        return self._limits[i, k]

    def near_roads(self, box, reach: float = 0.0):
        return self.road_tree.query(box, predicate="dwithin", distance=self.max_reach + reach)

    def on_roads(self, i: int, box, car_only: bool = False) -> list[int]:
        """The roads ``box``, standing for house ``i``, reaches onto."""
        out = []
        for k in self.near_roads(box):
            k = int(k)
            road = self.roads[k]
            if car_only and not road.car:
                continue
            reach = self.limit(i, k)
            if reach <= 0.0 or box.distance(road.line) >= reach:
                continue
            x0, z0, x1, z1 = box.bounds
            by = reach + 1.0
            near = shapely.clip_by_rect(road.line, x0 - by, z0 - by, x1 + by, z1 + by)
            if box.intersection(near.buffer(reach, cap_style="flat")).area > _EPS_AREA_M2:
                out.append(k)
        return out

    def first_hits(self, boxes: np.ndarray, owners: np.ndarray) -> list[int]:
        """The ``owners`` whose ``boxes`` reach onto a road: all of them
        tested at once, and only the ones on a surface one by one."""
        if not len(boxes) or not self.roads:
            return []
        reach = np.asarray([r.reach for r in self.roads])
        at, k = self.road_tree.query(boxes, predicate="dwithin", distance=self.max_reach)
        close = shapely.distance(boxes[at], self.road_tree.geometries[k]) < reach[k]
        return [int(owners[j]) for j in np.unique(at[close])
                if self.on_roads(int(owners[j]), boxes[j])]

    # -- other houses --------------------------------------------------------

    def room(self, j: int):
        """What house ``j`` keeps from others: its box and its fallback's
        (``building_overlap.placed_box``)."""
        if j not in self._room:
            from services.building_overlap import placed_box

            self._room[j] = placed_box(self.buildings[j], self.transformer)
        return self._room[j]

    def neighbours(self, box, reach: float, without) -> list:
        # Their own shifts since the tree was made, and their fallbacks.
        far = reach + rules.MAX_SHIFT_M + _FALLBACK_REACH_M
        out = []
        for n in self.tree.query(box, predicate="dwithin", distance=far):
            j = int(self.index[n])
            if j in without or j in self.gone:
                continue
            room = self.room(j)
            if room is not None and room.distance(box) <= reach:
                out.append(room)
        return out

    def clear(self, i: int, box, others, water, water_before: float, car_only: bool) -> bool:
        """May ``box`` stand for house ``i``, among ``others`` and ``water``
        (``solid_near``)?"""
        from config.buildings import BUILDING_OVERLAP_MAX_SHARE

        if self.on_roads(i, box, car_only):
            return False
        for other in others:
            if box.intersection(other).area > BUILDING_OVERLAP_MAX_SHARE * min(box.area, other.area):
                return False
        if self.rail_bed is not None and box.intersects(self.rail_bed):
            return False
        return self.wet(water, box) <= water_before + _EPS_AREA_M2

    def solid_near(self, box, reach: float) -> list:
        """The water and canopies within ``reach`` of ``box``, cut to there:
        a lake's outline can have thousands of points."""
        window = shapely.box(*box.buffer(reach).bounds)
        return [self.solid[int(k)].intersection(window) for k in self.solid_tree.query(window)
                if self.solid[int(k)].intersects(window)]

    @staticmethod
    def wet(water: list, box) -> float:
        return sum(float(piece.intersection(box).area) for piece in water)

    # -- moving --------------------------------------------------------------

    def shift(self, members: dict[int, object], car_only: bool) -> Optional[tuple[float, float]]:
        """The shortest shift that puts every box of ``members`` (house ->
        box, moved as one) where it may stand, or None within
        ``MAX_SHIFT_M``. Looked for close by first: most are short, and one
        found there is the shortest there is."""
        for cap in (_NEAR_M, rules.MAX_SHIFT_M):
            found = self._shift_within(members, car_only, cap)
            if found is not None:
                return found
        return None

    def _shift_within(self, members: dict[int, object], car_only: bool,
                      cap: float) -> Optional[tuple[float, float]]:
        from config.buildings import BUILDING_OVERLAP_MAX_SHARE

        around = {i: self.neighbours(box, cap, members) for i, box in members.items()}
        water = {i: self.solid_near(box, cap) for i, box in members.items()}
        before = {i: self.wet(water[i], self.boxes[i]) for i in members}

        def fits(x: float, z: float) -> bool:
            return all(self.clear(i, shapely.affinity.translate(box, x, z), around[i],
                                  water[i], before[i], car_only)
                       and self._inside(i, box, x, z) for i, box in members.items())

        def nearest(blocked: list):
            """The free shifts, and the shortest of them."""
            pieces = np.concatenate(blocked) if blocked else np.empty(0, dtype=object)
            free = here.buffer(cap, quad_segs=16).difference(
                shapely.union_all(pieces[shapely.dwithin(pieces, here, cap)]))
            if free.is_empty:
                return None, None
            return free, shapely.get_coordinates(shapely.shortest_line(here, free))[1]

        here = shapely.Point(0.0, 0.0)
        # First against the roads the houses stand on alone: the shortest
        # way off those is the shortest of all when nothing else is there.
        blocked = []
        for i, box in members.items():
            corners = shapely.get_coordinates(box)[:4]
            x0, z0, x1, z1 = box.bounds
            window = (x0 - cap, z0 - cap, x1 + cap, z1 + cap)
            for k in self.on_roads(i, box, car_only):
                blocked.append(_grown_by(_road_pieces(
                    self.roads[k].line, self.limit(i, k) + _SLACK_M, window), corners))
        free, first = nearest(blocked)
        if free is None:
            return None
        if fits(*first):
            return float(first[0]), float(first[1])

        blocked = []
        for i, box in members.items():
            others = around[i]
            corners = shapely.get_coordinates(box)[:4]
            pieces = []
            x0, z0, x1, z1 = box.bounds
            window = (x0 - cap, z0 - cap, x1 + cap, z1 + cap)
            for k in self.near_roads(box, cap):
                k = int(k)
                reach = self.limit(i, k)
                if reach > 0.0 and (self.roads[k].car or not car_only):
                    pieces.append(_road_pieces(self.roads[k].line, reach + _SLACK_M, window))
            for other in others:
                hull = other.convex_hull
                side = min(self._short_side(hull), self._short_side(box))
                core = hull.buffer(-BUILDING_OVERLAP_MAX_SHARE * side + _SLACK_M, join_style="mitre")
                if not core.is_empty:
                    ring = shapely.get_coordinates(core)
                    # Eight points each, as the road's pieces, by repeating.
                    pieces.append(ring[np.minimum(np.arange(max(8, len(ring))), len(ring) - 1)][None])
            for points in {p.shape[1] for p in pieces}:
                blocked.append(_grown_by(
                    np.concatenate([p for p in pieces if p.shape[1] == points]), corners))
        free, first = nearest(blocked)
        if free is None:
            return None
        if fits(*first):
            return float(first[0]), float(first[1])
        # What the shapes do not hold (water, a rail bed, a house of an odd
        # shape) stands there: the nearest of the free spots that will do.
        edge = shapely.get_coordinates(shapely.segmentize(free.boundary, 0.5))
        steps = np.arange(-cap, cap + 0.5, 1.0)
        grid = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        spots = np.concatenate([edge, grid[shapely.contains_xy(free, grid[:, 0], grid[:, 1])]])
        for spot in spots[np.argsort(np.hypot(spots[:, 0], spots[:, 1]))]:
            if fits(float(spot[0]), float(spot[1])):
                return float(spot[0]), float(spot[1])
        return None

    @staticmethod
    def _short_side(shape) -> float:
        pts = shapely.get_coordinates(shapely.oriented_envelope(shape))
        return float(min(np.hypot(*(pts[1] - pts[0])), np.hypot(*(pts[2] - pts[1]))))

    def _inside(self, i: int, box, x: float, z: float) -> bool:
        """A house whose centre is on the terrain stays on it."""
        w, d = self.transformer.terrain_size_m
        cx, cz = self.centres[i]
        if not (0 <= cx <= w and 0 <= cz <= d):
            return True
        return 0 <= cx + x <= w and 0 <= cz + z <= d

    def box_of(self, prefab: str, yaw: float, centre):
        return shapely.Polygon(_corners([prefab], [yaw], [centre])[0])

    def stand(self, i: int, box, shift: tuple[float, float]) -> None:
        """House ``i`` stands in ``box`` moved by ``shift``."""
        if shift != (0.0, 0.0):
            self.centres[i] += shift
            lon, lat = self.transformer.local_to_wgs84(*self.centres[i])
            self.buildings[i]["center"] = [float(lon), float(lat)]
            box = shapely.affinity.translate(box, *shift)
        self.boxes[i] = box
        self.changed.add(i)
        self._room.pop(i, None)


def _smaller(building: dict, packs, road_bearing: Optional[float], than_m2: float) -> list[tuple[str, str, float]]:
    """``(category, prefab, yaw)`` of what may stand for ``building`` instead
    and is smaller than ``than_m2``: its own kind first, the largest first."""
    from config.buildings import (
        SHOP_HOUSE_FOR_GROUP,
        building_catalogue,
        building_front_yaw,
        building_variant,
        building_yaw_deg,
        church_tower_yaw,
        prefab_footprint_m2,
        shop_house_faces_road,
    )

    known, ladders, large = building_catalogue(packs)
    own = building.get("prefab_category") or "Building_Generic"
    bearing = float(building.get("footprint_bearing_deg") or 0.0)
    least = rules.MIN_SWAP_SHARE * float(building.get("footprint_bbox_m2") or 0.0)
    out, seen = [], set()
    for category in (own, *rules.NEIGHBOUR_KINDS.get(own, ())):
        if category == "Building_Shop":
            house = SHOP_HOUSE_FOR_GROUP.get(building.get("shop_group") or "")
            group = [house] if (house and road_bearing is not None
                                and shop_house_faces_road(house, bearing, road_bearing)) else []
        else:
            group = [known.get(category), *ladders.get(category, ()), *large.get(category, ())]
        sized = {p: prefab_footprint_m2(p) for p in group if p and p not in seen}
        for path in sorted((p for p, m2 in sized.items() if m2 and least <= m2 < than_m2),
                           key=lambda p: (-sized[p], p)):
            seen.add(path)
            prefab = building_variant(path, building.get("osm_id"))
            yaw = church_tower_yaw(prefab, building_yaw_deg(prefab, bearing))
            out.append((category, prefab, building_front_yaw(prefab, yaw, road_bearing)))
    return out


def _may_swap(building: dict) -> bool:
    from config.scandi_objects import FUEL_SHOP

    return ((building.get("row_count") or 1) < 2
            and building.get("prefab_category") not in rules.NEVER_SWAPPED
            and building.get("enfusion_prefab") != FUEL_SHOP
            and bool((building.get("footprint_box_m") or [0])[0]))


def _road_bearing(town: _Town, i: int) -> Optional[float]:
    """The way from house ``i`` to its road (#542): its own, or for one
    whose model has no measured entrance, looked up for all of them at the
    first time of asking."""
    own = town.buildings[i].get("road_bearing_deg")
    if own is not None:
        return float(own)
    if town.bearings is None:
        from services.building_fronts import road_bearings

        ask = [j for j in map(int, town.index) if town.buildings[j].get("road_bearing_deg") is None]
        town.bearings = dict(zip(ask, road_bearings(
            [town.buildings[j]["center"][:2] for j in ask], town.road_features)))
    return town.bearings.get(i)


def _settle(town: _Town, body: list[int], car_only: bool) -> Optional[dict]:
    """Put the houses of ``body`` clear of the roads: what was done, or
    None when nothing will do."""
    members = {i: town.boxes[i] for i in body}
    move = town.shift(members, car_only)
    if move is not None:
        for i, box in members.items():
            town.stand(i, box, move)
        return {"how": "moved", "shift_m": math.hypot(*move)}
    return None if len(body) > 1 else _swap(town, body[0], car_only)


def _swap(town: _Town, i: int, car_only: bool, without=()) -> Optional[dict]:
    """Give house ``i`` the largest smaller prefab that stands clear of the
    roads, none of ``without``: what was done, or None."""
    building = town.buildings[i]
    if not _may_swap(building):
        return None
    own = building.get("prefab_category")
    for category, prefab, yaw in _smaller(
            building, town.packs, _road_bearing(town, i), town.boxes[i].area - 1e-6):
        if prefab in without:
            continue
        box = town.box_of(prefab, yaw, town.centres[i])
        move = town.shift({i: box}, car_only)
        if move is None:
            continue
        was = building["enfusion_prefab"]
        building["enfusion_prefab"], building["rotation_deg"] = prefab, yaw
        building["prefab_category"] = category
        town.stand(i, box, move)
        return {"how": "swapped", "shift_m": math.hypot(*move), "from": was, "to": prefab,
                "kind": "own" if category == own else "neighbour"}
    return None


def _safe_fallbacks(town: _Town) -> int:
    """Give every pack house whose base game stand-in would reach onto a road
    a smaller one that does not (``FALLBACK_KEY``), and one that was moved or
    swapped here also where it would reach into a neighbour. Returns how
    many."""
    from config.buildings import BUILDING_OVERLAP_MAX_SHARE
    from config.buildings import BUILDING_PREFAB_ADDON, BUILDING_PREFAB_FOUNDATION_M
    from services.building_pads import base_fallback

    who, what = [], []
    for i in town.index:
        i = int(i)
        building = town.buildings[i]
        if i in town.gone or building.get("enfusion_prefab") not in BUILDING_PREFAB_ADDON:
            continue
        fallback = base_fallback(building)
        if fallback is not None:
            who.append(i)
            what.append(fallback)
    if not who:
        return 0
    boxes = shapely.polygons(_corners([f[0] for f in what], [f[1] for f in what], town.centres[who]))
    hits = [i for i in town.first_hits(boxes, np.asarray(who))
            if not town.on_roads(i, town.boxes[i])]
    size = dict(zip(who, boxes))
    hits += [i for i in sorted(town.changed & (set(who) - set(hits))) if any(
        size[i].intersection(other).area > BUILDING_OVERLAP_MAX_SHARE * min(size[i].area, other.area)
        for other in town.neighbours(size[i], 0.0, {i}))]
    for i in hits:
        building = town.buildings[i]
        others = town.neighbours(size[i], 0.0, {i})
        water = town.solid_near(size[i], 0.0)
        deeper = BUILDING_PREFAB_FOUNDATION_M.get(building["enfusion_prefab"], 0.0)
        building[FALLBACK_KEY] = None
        for _, prefab, yaw in _smaller(building, None, building.get("road_bearing_deg"),
                                       size[i].area - 1e-6):
            box = town.box_of(prefab, yaw, town.centres[i])
            if (BUILDING_PREFAB_FOUNDATION_M.get(prefab, 0.0) > deeper
                    and town.clear(i, box, others, water, town.wet(water, size[i]), False)):
                building[FALLBACK_KEY] = [prefab, yaw]
                break
        town._room.pop(i, None)
    return len(hits)


def clear_roads_of_houses(
    buildings: Optional[list[dict]], roads: Optional[dict], transformer,
    water: Optional[dict] = None, railways: Optional[dict] = None,
    landmarks: Optional[dict] = None, packs=(), track: bool = False,
    evicted: Optional[list] = None, ground=None,
) -> Optional[dict]:
    """Move, swap or drop the houses of ``buildings`` (in place) that would
    stand on a road of the classified network ``roads`` (WGS84). Returns the
    counts, or None when no house does.

    ``evicted``: the overlap pass's ``(building, evicted_by)`` pairs, which
    lose the ones that would come back onto a road. ``ground``: (x, z) arrays
    -> heights (``ramps_off_roads.DemGround``); without it no ramp is looked
    at."""
    from services.building_overlap import _precedence
    from services.landmarks import hold_claimed_buildings
    from services.railways import bed_tops
    from services.ramps_off_roads import clear_roads_of_ramps, clear_roads_of_stand_ins

    if not buildings or not getattr(transformer, "terrain_size_m", None):
        return None
    built = built_roads(roads, transformer)
    if not built:
        return None
    town = _Town(
        buildings, built, transformer,
        _waters(water, transformer) + _canopies(landmarks, transformer),
        bed_tops(railways, transformer, track), tuple(packs or ()), roads)
    # What a landmark stands for (a mast, a canopy) is its landmark's.
    free = {id(b) for b in hold_claimed_buildings(
        (landmarks or {}).get("features") or [], buildings)[1]}
    hits = [i for i in town.first_hits(town.boxes[town.index], town.index)
            if id(buildings[i]) in free]

    if evicted:
        waiting = _Town([pair[0] for pair in evicted], built, transformer, [], None, (), roads)
        bad = {i for i in waiting.first_hits(waiting.boxes[waiting.index], waiting.index)
               if waiting.on_roads(i, waiting.boxes[i], car_only=True)}
        evicted[:] = [pair for i, pair in enumerate(evicted) if i not in bad]

    changes: list[dict] = []
    if hits:
        def row(b: dict):
            return (b.get("source"), b.get("osm_type"), b.get("osm_id"))

        rows: dict[tuple, list[int]] = {}
        for i in town.index:
            if (buildings[i].get("row_count") or 1) > 1:
                rows.setdefault(row(buildings[i]), []).append(int(i))
        bodies, taken = [], set()
        for i in sorted(hits, key=lambda i: _precedence(buildings[i])):
            if i not in taken:
                joined = (buildings[i].get("row_count") or 1) > 1
                bodies.append(rows[row(buildings[i])] if joined else [i])
                taken.update(bodies[-1])

        def attempt(waiting: list[list[int]], car_only: bool) -> list[list[int]]:
            left = []
            for body in waiting:
                before = {i: (town.boxes[i].centroid, buildings[i]["enfusion_prefab"]) for i in body}
                if car_only and not any(town.on_roads(i, town.boxes[i], True) for i in body):
                    left.append(body)
                    continue
                done = _settle(town, body, car_only)
                if done is None:
                    left.append(body)
                    continue
                for i in body:
                    buildings[i][SETTLED_KEY] = done["how"]
                    at, was = before[i]
                    changes.append({**done, "osm_id": buildings[i].get("osm_id"),
                                    "prefab": was, "at": [round(at.x, 1), round(at.y, 1)]})
            return left

        # Again once the others have moved; then with only the car roads.
        left = attempt(bodies, False)
        left = attempt(left, False) if changes else left
        left = attempt(left, True)
        for i in (i for body in left for i in body):
            if town.on_roads(i, town.boxes[i], car_only=True):
                town.gone.add(i)
                changes.append({
                    "how": "dropped", "osm_id": buildings[i].get("osm_id"),
                    "prefab": buildings[i]["enfusion_prefab"],
                    "at": [round(float(v), 1) for v in town.centres[i]]})
    on_paths = [i for i in hits if i not in town.gone and town.on_roads(i, town.boxes[i])]
    for i in on_paths:
        buildings[i].pop(SETTLED_KEY, None)
        changes.append({
            "how": "kept_on_path", "osm_id": buildings[i].get("osm_id"),
            "prefab": buildings[i]["enfusion_prefab"],
            "at": [round(float(v), 1) for v in town.centres[i]]})
    ramps, ramp_changes = clear_roads_of_ramps(town, ground)
    fallbacks = _safe_fallbacks(town)
    stand_ins, stand_in_changes = clear_roads_of_stand_ins(town, ground)
    if not (hits or fallbacks or ramps["ramps_on_roads"] or stand_ins["stand_ins_on_roads"]):
        return None

    how = Counter(c["how"] for c in changes)
    shifts = sorted(c["shift_m"] for c in changes if c.get("shift_m"))
    stats = {
        "considered": len(buildings), "on_roads": len(hits),
        "moved": how["moved"], "swapped": how["swapped"],
        "swapped_neighbour_kind": sum(c.get("kind") == "neighbour" for c in changes),
        "dropped": how["dropped"], "kept_on_paths": how["kept_on_path"],
        "median_shift_m": round(shifts[len(shifts) // 2], 2) if shifts else 0.0,
        "max_shift_m": round(shifts[-1], 2) if shifts else 0.0,
        "smaller_fallbacks": fallbacks,
        **ramps,
        **stand_ins,
        "changes": [{**c, **({"shift_m": round(c["shift_m"], 2)} if "shift_m" in c else {}),
                     **{k: c[k].rsplit("/", 1)[-1] for k in ("prefab", "from", "to") if k in c}}
                    for c in changes + ramp_changes + stand_in_changes],
    }
    if town.gone:
        buildings[:] = [b for i, b in enumerate(buildings) if i not in town.gone]
    return stats


def clear_roads_of_houses_step(building_features: Optional[dict], roads, transformer, job=None, **around):
    """``clear_roads_of_houses`` for the pipeline: a failure leaves the
    houses as they were."""
    import contextlib
    import copy

    buildings = (building_features or {}).get("buildings")
    if not buildings or transformer is None:
        return None
    evicted = building_features.get("overlap_evicted")
    before = list(buildings), [dict(b) for b in buildings], copy.copy(evicted)
    try:
        with around.get("ground") or contextlib.nullcontext():
            stats = clear_roads_of_houses(buildings, roads, transformer, evicted=evicted, **around)
    except Exception:  # noqa: BLE001 - a step may not fail the job
        logger.warning("Houses could not be kept off the roads", exc_info=True)
        for building, was in zip(before[0], before[1]):
            building.clear()
            building.update(was)
        buildings[:] = before[0]
        if evicted is not None:
            evicted[:] = before[2]
        return None
    if stats is None:
        return None
    summary = building_features.setdefault("stats", {})
    summary["off_roads"] = {k: v for k, v in stats.items() if k != "changes"}
    if stats["dropped"]:
        summary["total"] = len(buildings)
        summary["by_type"] = dict(Counter(b.get("building_type") for b in buildings))
    logger.info("Houses off the roads (#843): %s", {k: v for k, v in stats.items() if k != "changes"})
    for change in stats["changes"]:
        logger.info("Houses off the roads (#843): %s", change)
    if job and stats["on_roads"]:
        job.add_log(
            f"Buildings: {stats['on_roads']} would have stood on a road or path; {stats['moved']} moved "
            f"(at most {stats['max_shift_m']:.1f} m), {stats['swapped']} given a smaller model, "
            f"{stats['dropped']} left out, {stats['kept_on_paths']} still reach a footpath")
    if job and stats["ramps_on_roads"]:
        job.add_log(
            f"Buildings: the garage ramp or steps of {stats['ramps_on_roads']} villa(s) would have stood "
            f"over a road; {stats['ramps_turned']} turned, {stats['ramps_moved']} moved, "
            f"{stats['ramps_swapped']} given another model, {stats['ramps_kept']} kept as they are")
    if job and stats["stand_ins_moved"]:
        job.add_log(
            f"Buildings: {stats['stand_ins_moved']} more moved on steep plots, where the base game house "
            f"that takes their place would have had its steps on a road")
    return stats
