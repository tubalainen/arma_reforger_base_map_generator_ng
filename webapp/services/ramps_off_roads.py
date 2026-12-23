"""Garage ramps and front steps keep off the roads (issue #847).

The pack's villas have a concrete ramp and a flight of steps on both long
sides (``config.houses_off_roads.ENTRY_PARTS``). They lie under a level plot,
but where the ground falls away from the floor they come out, up to 6.8 m past
the wall, and closed roads in Mariefred and Gamla stan.

After ``services.houses_off_roads`` has put the houses' boxes clear, each such
part is held against the roads as far out as it shows: where its top is more
than ``PART_SHOWS_M`` above the ground. Where that reaches onto a road, the
villa is

1. turned half round, where it stands;
2. or moved, turned or not, at most ``MAX_SHIFT_M`` from where it was mapped;
3. or given a smaller model without such parts;
4. or left as it is. No house is left out for its ramp.

This runs before the heightmap is made, so the ground is read from the
elevation model as it was downloaded (``DemGround``), before the road beds and
plots are levelled. Where that cannot be read, no part shows and nothing is
changed.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import shapely

from config import houses_off_roads as rules

logger = logging.getLogger(__name__)

_STEP_M = 0.25      # along a part, outwards
_GRID_M = 0.5       # between the places tried
_NEAR_M = 2.5       # tried before the places further off
_REACH_M = 7.0      # further out than any part
_COUNTS = ("ramps_on_roads", "ramps_turned", "ramps_moved", "ramps_swapped", "ramps_kept")


class DemGround:
    """The ground's height at terrain-local points, from the GeoTIFF the
    heightmap will be made of. Only the window asked for is read; NaN where
    there is no data. The file stays open inside a ``with``."""

    def __init__(self, dem_bytes, transformer):
        self.dem_bytes, self.transformer = dem_bytes, transformer
        self._held = self._dem = self._to_dem = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for held in (self._dem, self._held):
            if held is not None:
                held.close()
        self._held = self._dem = self._to_dem = None

    def _open(self):
        if self._dem is None:
            from pyproj import Transformer
            from rasterio.io import MemoryFile

            self._held = MemoryFile(self.dem_bytes)
            self._dem = self._held.open()
            crs = self._dem.crs.to_wkt() if self._dem.crs else "EPSG:4326"
            self._to_dem = Transformer.from_crs(self.transformer.crs, crs, always_xy=True)
        return self._dem

    def __call__(self, x, z) -> np.ndarray:
        from rasterio.windows import Window
        from scipy.ndimage import map_coordinates

        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        out = np.full(x.shape, np.nan)
        min_x, min_y, _, _ = self.transformer.terrain_bounds_projected
        dem = self._open()
        px, py = self._to_dem.transform((min_x + x).ravel(), (min_y + z).ravel())
        t = ~dem.transform
        col = t.a * px + t.b * py + t.c - 0.5       # from pixel centres
        row = t.d * px + t.e * py + t.f - 0.5
        ok = (col >= 0) & (row >= 0) & (col <= dem.width - 1) & (row <= dem.height - 1)
        if not ok.any():
            return out
        c0, r0 = int(col[ok].min()), int(row[ok].min())
        c1 = min(int(col[ok].max()) + 2, dem.width)
        r1 = min(int(row[ok].max()) + 2, dem.height)
        data = dem.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
        if dem.nodata is not None:
            data[data == dem.nodata] = np.nan
        out.ravel()[ok] = map_coordinates(data, [row[ok] - r0, col[ok] - c0], order=1, mode="nearest")
        return out


def showing_parts(prefab, rotation_deg, centres, ground) -> np.ndarray:
    """What shows of each of ``prefab``'s ramps and steps when its box centre
    stands at each of ``centres`` (n, 2): (n, parts) rectangles from the wall
    to as far out as the part shows, None where it does not."""
    from config.buildings import (
        BUILDING_PREFAB_CENTRE_M,
        BUILDING_PREFAB_FOOTPRINT_M,
        building_floor_lift_m,
        building_sink_m,
        local_to_world,
        written_yaw_deg,
    )

    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    parts = rules.ENTRY_PARTS[prefab]
    yaw = written_yaw_deg(rotation_deg)
    mid = BUILDING_PREFAB_CENTRE_M.get(prefab, (0.0, 0.0))
    depth = BUILDING_PREFAB_FOOTPRINT_M[prefab][1]
    origins = centres - np.asarray(local_to_world(*mid, yaw))
    lift = building_floor_lift_m(prefab) - building_sink_m(prefab)

    # Every point in one go: the heights are read from a file.
    walls = [mid[1] + part.out * depth / 2.0 for part in parts]
    tops, fars, xs, zs = [], [], [origins[:, :1]], [origins[:, 1:]]
    for part, wall in zip(parts, walls):
        inside = abs(wall - part.z)             # the part starts inside the box
        far = np.arange(_STEP_M / 2, part.top[-1][0] - inside, _STEP_M)
        across = np.array([-0.8, 0.0, 0.8]) * part.half_width + part.x
        east, north = _to_world(across[:, None], wall + part.out * far[None, :], yaw)
        fars.append(far)
        tops.append(part.y + np.interp(far + inside, *zip(*part.top)))
        xs.append(origins[:, :1] + east.ravel())
        zs.append(origins[:, 1:] + north.ravel())
    heights = ground(np.concatenate(xs, axis=1), np.concatenate(zs, axis=1))
    floors, at = heights[:, 0] + lift, 1

    out = np.full((len(centres), len(parts)), None, dtype=object)
    for k, (part, wall, far, top) in enumerate(zip(parts, walls, fars, tops)):
        under = heights[:, at:at + 3 * len(far)].reshape(-1, 3, len(far))
        at += 3 * len(far)
        with np.errstate(invalid="ignore"):
            shows = (floors[:, None, None] + top - under > rules.PART_SHOWS_M).any(axis=1)
        some = np.flatnonzero(shows.any(axis=1))
        if not len(some):
            continue
        reach = (shows[some] * (far + _STEP_M / 2)).max(axis=1)
        lx = part.x + part.half_width * np.array([-1.0, 1.0, 1.0, -1.0])
        lz = wall + part.out * reach[:, None] * np.array([0.0, 0.0, 1.0, 1.0])
        east, north = _to_world(np.broadcast_to(lx, lz.shape), lz, yaw)
        out[some, k] = shapely.polygons(np.stack(
            [origins[some, :1] + east, origins[some, 1:] + north], axis=-1))
    return out


def _to_world(x, z, yaw_deg: float):
    """``config.buildings.local_to_world`` for arrays."""
    t = math.radians(yaw_deg)
    return x * math.cos(t) + z * math.sin(t), -x * math.sin(t) + z * math.cos(t)


def _on_roads(town, shapes: np.ndarray, car_only: bool) -> np.ndarray:
    """(n,) whether any of each row of ``shapes`` (n, parts) reaches onto a
    road's surface, less the tolerance."""
    hit = np.zeros(len(shapes), dtype=bool)
    rows, cols = np.nonzero(shapely.is_geometry(shapes))
    if not len(rows):
        return hit
    flat = shapes[rows, cols]
    around = shapely.box(*shapely.total_bounds(flat))
    for k in town.near_roads(around):
        road = town.roads[int(k)]
        if road.car or not car_only:
            hit[rows[shapely.dwithin(flat, road.line, road.reach - 1e-6)]] = True
    return hit


def _spots() -> np.ndarray:
    steps = np.arange(-rules.MAX_SHIFT_M, rules.MAX_SHIFT_M + _GRID_M / 2, _GRID_M)
    grid = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    far = np.hypot(grid[:, 0], grid[:, 1])
    order = np.argsort(far, kind="stable")
    return grid[order][far[order] <= rules.MAX_SHIFT_M]


def _turn_or_move(town, i: int, ground, car_only: bool, now: np.ndarray):
    """Villa ``i`` turned half round where it stands, else moved the shortest
    way: what was done, or None. ``now``: its parts that show today."""
    building = town.buildings[i]
    prefab, yaw = building["enfusion_prefab"], float(building.get("rotation_deg") or 0.0)
    joined = (building.get("row_count") or 1) > 1
    spots = _spots()[:1] if joined else _spots()
    spots = spots[np.hypot(*(town.centres[i] + spots - town.mapped[i]).T) <= rules.MAX_SHIFT_M]
    around = town.neighbours(town.boxes[i], rules.MAX_SHIFT_M, {i})
    water = town.solid_near(town.boxes[i], rules.MAX_SHIFT_M)
    wet = town.wet(water, town.boxes[i])

    def into_others(shapes) -> float:
        return sum(s.intersection(o).area for s in shapes if s is not None for o in around)

    before = into_others(now)
    far = np.hypot(spots[:, 0], spots[:, 1])
    # The places close by first: most are found there.
    for ring in (spots[far <= _NEAR_M], spots[far > _NEAR_M]):
        tries = []
        for turned in (True, False) if len(ring) else ():
            angle = round((yaw + 180.0) % 360.0, 2) if turned else building.get("rotation_deg")
            shapes = showing_parts(prefab, angle, town.centres[i] + ring, ground)
            for n in np.flatnonzero(~_on_roads(town, shapes, car_only)):
                tries.append((float(np.hypot(*ring[n])), turned, int(n), angle, shapes[n]))
        for shift, turned, n, angle, shapes in sorted(tries, key=lambda t: t[:3]):
            box = town.box_of(prefab, angle, town.centres[i])
            move = float(ring[n][0]), float(ring[n][1])
            there = shapely.affinity.translate(box, *move)
            if (town.clear(i, there, around, water, wet, car_only) and town._inside(i, box, *move)
                    and into_others(shapes) <= before + 0.5):
                if turned:
                    building["rotation_deg"] = angle
                town.stand(i, box, move)
                return {"how": "ramp_moved" if shift else "ramp_turned", "shift_m": shift, "turned": turned}
    return None


def _settle(town, i: int, ground, car_only: bool, now: np.ndarray):
    from services.houses_off_roads import _swap

    done = _turn_or_move(town, i, ground, car_only, now)
    if done is None:
        done = _swap(town, i, car_only, without=rules.ENTRY_PARTS.keys() | rules.OTHER_MODELS_WITH_PARTS)
        if done is not None:
            done["how"] = "ramp_swapped"
    return done


def clear_roads_of_ramps(town, ground) -> tuple[dict, list[dict]]:
    """Keep the ramps and steps of ``town``'s villas off its roads: the counts
    and what was done to each."""
    from services.houses_off_roads import SETTLED_KEY

    counts, changes = dict.fromkeys(_COUNTS, 0), []
    if ground is None:
        return counts, changes
    for i in map(int, town.index):
        building = town.buildings[i]
        prefab = building.get("enfusion_prefab")
        if i in town.gone or prefab not in rules.ENTRY_PARTS:
            continue
        if not len(town.near_roads(town.boxes[i], _REACH_M)):
            continue
        try:
            now = showing_parts(prefab, building.get("rotation_deg"), town.centres[i], ground)
            if not _on_roads(town, now, False)[0]:
                continue
            at = [round(float(v), 1) for v in town.centres[i]]
            done = _settle(town, i, ground, False, now[0])
            if done is None and _on_roads(town, now, True)[0]:
                done = _settle(town, i, ground, True, now[0])
        except Exception:  # noqa: BLE001 - the ground could not be read
            logger.warning("Ramps not checked against the roads", exc_info=True)
            break
        done = done or {"how": "ramp_kept"}
        counts["ramps_on_roads"] += 1
        counts[done["how"].replace("ramp_", "ramps_")] += 1
        # Settled as the houses are: its box stands clear of every road.
        if done["how"] in ("ramp_moved", "ramp_swapped") and not town.on_roads(i, town.boxes[i]):
            building[SETTLED_KEY] = done["how"].removeprefix("ramp_")
        changes.append({**done, "osm_id": building.get("osm_id"), "prefab": prefab, "at": at})
    return counts, changes
