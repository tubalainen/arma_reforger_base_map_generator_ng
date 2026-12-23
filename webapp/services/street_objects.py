"""Where the pack's landmarks and street objects stand (issue #766).

``use_pack`` swaps the base game's bus shelters, stop signs and water towers
in ``services.landmarks``'s plan for the pack's, and picks the prefab of each
street object; ``place_street_object`` finds each one its ground. The numbers
are ``config.scandi_landmarks``'s.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Optional

from config.scandi_landmarks import (
    FLAGPOLE_BARE,
    FUEL_PUMP,
    FUEL_PUMPS_ALONG_M,
    FUEL_SIGN_ALONG_M,
    FUEL_SIGN_EDGE_GAP_M,
    NOTICE_BOARD_COUNTRY,
    SHELTER_COUNTRY,
    SHELTER_TOWN,
    STOP_SIGN,
    STREET_CLEARANCE_DEFAULT_M,
    STREET_CLEARANCE_M,
    STREET_FRONT_DEG,
    STREET_MAX_DROP_M,
    STREET_OBJECTS,
    STREET_ROAD_REACH_DEFAULT_M,
    STREET_ROAD_REACH_M,
    STREET_SHIFT_DEFAULT_M,
    STREET_SHIFT_MAX_M,
    STREET_SHIFT_STEP_M,
    SWEDISH_ONLY,
    TOWN_MIN_BUILDINGS,
    TOWN_REACH_M,
    WATER_TOWER_BRICK,
    WATER_TOWER_MAX_DROP_M,
    WATER_TOWER_WIDE,
    WATER_TOWER_WIDE_FROM_M,
    landmark_row,
)


NOT_A_STREET = frozenset({
    "service", "footway", "path", "cycleway", "bridleway", "steps", "pedestrian",
    "track", "platform", "corridor"})


def town_test(building_centres) -> Callable[[float, float], bool]:
    """``town(x, z)``: are there ``TOWN_MIN_BUILDINGS`` of
    ``building_centres`` (terrain metres) within ``TOWN_REACH_M``?"""
    import numpy as np
    from scipy.spatial import cKDTree

    centres = np.asarray(list(building_centres), dtype=float).reshape(-1, 2)
    if not len(centres):
        return lambda x, z: False
    tree = cKDTree(centres)
    return lambda x, z: len(tree.query_ball_point((x, z), TOWN_REACH_M)) >= TOWN_MIN_BUILDINGS


def use_pack(spots: list, town: Callable[[float, float], bool], country: Optional[str]) -> list:
    """``spots`` (``services.landmarks.LandmarkSpot``) with the pack's
    prefabs: the swaps, and each street object's own. ``country`` is the
    map's; what is Swedish only is left out elsewhere."""
    swedish = (country or "").upper() == "SE"
    out = []
    for spot in spots:
        if spot.kind == "bus_stop":
            if spot.shelter:
                spot = replace(spot, prefab=SHELTER_TOWN if town(spot.x, spot.z) else SHELTER_COUNTRY)
            if swedish:
                spot = replace(spot, sign=STOP_SIGN,
                               prefab=spot.prefab if spot.shelter else STOP_SIGN)
        elif spot.kind == "water_tower" and spot.prefab != "WaterTower_USSR_02_short":
            # Below 10 m (the short base-game tower) neither is right.
            wide = (spot.diameter_m >= WATER_TOWER_WIDE_FROM_M if spot.diameter_m
                    else spot.osm_id % 2 == 0)
            spot = replace(spot, instead=(WATER_TOWER_WIDE, WATER_TOWER_BRICK) if wide
                           else (WATER_TOWER_BRICK,))
        elif spot.kind in STREET_OBJECTS:
            if spot.kind in SWEDISH_ONLY and not swedish:
                continue
            choices = STREET_OBJECTS[spot.kind]
            prefab = choices[spot.osm_id % len(choices)]
            if spot.kind == "notice_board" and not town(spot.x, spot.z):
                prefab = NOTICE_BOARD_COUNTRY
            if spot.kind == "flagpole" and not swedish:
                prefab = FLAGPOLE_BARE
            spot = replace(spot, prefab=prefab)
        out.append(spot)
    return out


def pack_water_tower(spot, taken, drop: Callable) -> Optional[object]:
    """``spot`` as the first of its pack towers that has room and level
    ground, or None: then the base game's stands there."""
    from config.landmarks import LANDMARK_CLEARANCE_M
    from services.landmarks import footprint

    for prefab in spot.instead:
        tower = replace(spot, prefab=prefab)
        if (taken.what(footprint(tower, LANDMARK_CLEARANCE_M)) is None
                and drop(tower) <= WATER_TOWER_MAX_DROP_M):
            return tower
    return None


def _centred(spot, x: float, z: float, yaw: float):
    """``spot`` turned to ``yaw`` with its box's centre, not its origin, at
    ``(x, z)``."""
    p = landmark_row(spot.prefab)
    a = math.radians(yaw)
    s, c = math.sin(a), math.cos(a)
    return replace(spot, x=x - (p.centre_x * c + p.centre_z * s),
                   z=z - (-p.centre_x * s + p.centre_z * c), yaw=yaw % 360.0)


class RoadIndex:
    """The roads an object may face: every one on the ground, and the streets
    a petrol station lies on, not its own forecourt."""

    def __init__(self, roads: list):
        from shapely.strtree import STRtree

        near = [r for r in roads if not r.tunnel and not r.bridge]
        streets = [r for r in near if r.highway not in NOT_A_STREET]
        self._sets = {
            name: (some, STRtree([r.line for r in some]) if some else None)
            for name, some in (("any", near), ("street", streets))}

    def nearest(self, point, reach: float, which: str = "any"):
        roads, tree = self._sets[which]
        if tree is None:
            return None
        road = roads[int(tree.nearest(point))]
        return road if road.line.distance(point) <= reach else None


def _shifts(limit: float):
    yield 0.0
    for k in range(1, int(limit / STREET_SHIFT_STEP_M) + 1):
        yield k * STREET_SHIFT_STEP_M
        yield -k * STREET_SHIFT_STEP_M


def place_street_object(spot, roads: RoadIndex, taken, forecourt, drop: Callable) -> tuple[list, str]:
    """``(spots, reason)`` for one street object: the spots to write, or an
    empty list and why (the left-out count's name).

    ``taken``: what stands and
    every road; ``forecourt``: the same without service roads, which run
    under a petrol station's canopy. ``drop(spot)``: the fall of the ground
    under it."""
    from shapely.geometry import Point

    from services.landmarks import footprint

    point = Point(spot.x, spot.z)
    grow = STREET_CLEARANCE_M.get(spot.kind, STREET_CLEARANCE_DEFAULT_M)
    steep = STREET_MAX_DROP_M.get(spot.kind, math.inf)
    reach = STREET_ROAD_REACH_M.get(spot.kind, STREET_ROAD_REACH_DEFAULT_M)

    if spot.kind == "fuel_canopy":
        # Its long side, local X, along the mapped roof's.
        canopy = _centred(spot, spot.x, spot.z, (spot.axis_deg or 0.0) - 90.0)
        why = forecourt.what(footprint(canopy, grow))
        if why is not None:
            return [], why
        if drop(canopy) > steep:
            return [], "slope"
        out = [canopy]
        a = math.radians(canopy.yaw)
        for along in FUEL_PUMPS_ALONG_M:
            pump = replace(canopy, prefab=FUEL_PUMP, x=canopy.x + along * math.cos(a),
                           z=canopy.z - along * math.sin(a))
            if taken.what(footprint(pump, STREET_CLEARANCE_DEFAULT_M)) is None:
                out.append(pump)
        return out, ""

    road = roads.nearest(point, reach, "street" if spot.kind.startswith("fuel") else "any")

    if spot.kind == "fuel_sign":
        if road is None:
            return [], "no_road"
        s = road.line.project(point)
        why = "no_room"
        for along in FUEL_SIGN_ALONG_M:
            foot = road.line.interpolate(min(max(s + along, 0.0), road.line.length))
            away = math.atan2(spot.x - foot.x, spot.z - foot.y)
            out_m = road.half + FUEL_SIGN_EDGE_GAP_M + landmark_row(spot.prefab).size_x / 2
            sign = replace(spot, x=foot.x + out_m * math.sin(away), z=foot.y + out_m * math.cos(away),
                           yaw=(math.degrees(away) + 90.0) % 360.0)
            if taken.what(footprint(sign, grow)) is None:
                if drop(sign) <= steep:
                    return [sign], ""
                why = "slope"
        return [], why

    if road is None:
        here = _centred(spot, spot.x, spot.z, spot.yaw)
        why = taken.what(footprint(here, grow))
        if why is None and drop(here) > steep:
            why = "slope"
        return ([here], "") if why is None else ([], why)

    foot = road.line.interpolate(road.line.project(point))
    dx, dz = spot.x - foot.x, spot.z - foot.y
    dist = math.hypot(dx, dz)
    if dist < 1e-6:                       # mapped on the road: to its right
        s = road.line.project(point)
        a, b = road.line.interpolate(max(s - 1.0, 0.0)), road.line.interpolate(s + 1.0)
        dx, dz = b.y - a.y, -(b.x - a.x)
        dist = 0.0
    n = math.hypot(dx, dz) or 1.0
    dx, dz = dx / n, dz / n
    yaw = math.degrees(math.atan2(-dx, -dz)) - STREET_FRONT_DEG.get(spot.kind, 0.0)
    first = ""
    limit = STREET_SHIFT_MAX_M.get(spot.kind, STREET_SHIFT_DEFAULT_M)
    if dist < road.half:                  # from the built edge, not from under it
        limit += road.half
    for shift in _shifts(limit):
        if dist + shift < road.half:      # never on or across the road
            first = first or "road"
            continue
        here = _centred(spot, foot.x + dx * (dist + shift), foot.y + dz * (dist + shift), yaw)
        why = taken.what(footprint(here, grow))
        if why is None and drop(here) > steep:
            why = "slope"
        if why is None:
            return [here], ""
        first = first or why
    return [], first
