"""Masts, towers and boulders from OSM, as base-game prefabs (#390).

``plan_landmarks`` decides, per OSM point, whether it is placed and as which
prefab (config.landmarks), and ``landmark_entities`` turns the plan into the
entities landmarks.layer writes. Pure functions: the project generator
supplies the terrain heights and the ground that is taken.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from config.landmarks import (
    LANDMARK_CLEARANCE_M,
    LANDMARK_PREFABS,
    LANDMARK_SPRING_SINK_M,
    LANDMARK_STONES,
    LANDMARK_TOWER_DEFAULT,
    LANDMARK_TOWER_LADDER,
    LANDMARK_TOWER_TYPES,
)

logger = logging.getLogger(__name__)


@dataclass
class LandmarkSpot:
    kind: str          # "tower", "stone", "spring" or "control_tower" (#424)
    prefab: str        # a key of LANDMARK_PREFABS
    osm_id: int
    osm_type: str
    x: float           # terrain-local metres, east
    z: float           # terrain-local metres, north
    yaw: float         # degrees, compass bearing of local +Z
    name: str = ""


def _parse_height_m(value) -> Optional[float]:
    """An OSM ``height`` in metres (``"45"``, ``"45 m"``, ``"45m"``), or None."""
    if value in (None, ""):
        return None
    text = str(value).strip().lower().replace(",", ".")
    if text.endswith("m"):
        text = text[:-1].strip()
    try:
        height = float(text)
    except ValueError:
        return None
    return height if math.isfinite(height) and height > 0 else None


def tower_prefab(height_tag) -> str:
    """The transmitter tower for a mast or tower of the tagged height: the
    shortest at least as tall, else the tallest; untagged, the default."""
    height = _parse_height_m(height_tag)
    if height is None:
        return LANDMARK_TOWER_DEFAULT
    for prefab in LANDMARK_TOWER_LADDER:
        if LANDMARK_PREFABS[prefab].height >= height:
            return prefab
    return LANDMARK_TOWER_LADDER[-1]


def landmark_kind(props: dict, forest_furniture: bool = True) -> tuple[Optional[str], str]:
    """``(kind, reason)``: ``kind`` is "tower", "stone", "spring",
    "control_tower" or None (left out,
    and ``reason`` says why). An ``amenity=hunting_stand`` is
    services.forest_furniture's deer stand while that pass is on; with it
    off, the point is judged as before (a ``man_made=tower`` stays a tower)."""
    hunting_stand = (props.get("amenity") or "") == "hunting_stand"
    if hunting_stand and forest_furniture:
        return None, "hunting_stand"
    kind, reason = _landmark_kind(props)
    if kind is None and hunting_stand and reason == "other":
        return None, "hunting_stand"      # fetched only for forest furniture
    return kind, reason


def _landmark_kind(props: dict) -> tuple[Optional[str], str]:
    if props.get("building"):
        return None, "building"
    man_made = props.get("man_made") or ""
    # #424: an airfield control tower.
    if (props.get("aeroway") or "") == "tower" or (
            man_made == "tower" and (props.get("service") or "") == "aircraft_control"):
        return "control_tower", ""
    if man_made == "mast":
        return "tower", ""
    if man_made == "tower":
        if (props.get("tower_type") or "") in LANDMARK_TOWER_TYPES:
            return "tower", ""
        return None, "tower_type"
    if (props.get("natural") or "") == "stone":
        return "stone", ""
    if (props.get("natural") or "") == "spring":
        return "spring", ""
    return None, "other"


def _yaw(osm_id: int) -> float:
    """A fixed yaw per OSM object, so a map is the same on every run."""
    return float((int(osm_id) * 2654435761) % 360)


def plan_landmarks(
    collection: Optional[dict], transformer, bounds: tuple[float, float],
    forest_furniture: bool = True,
) -> tuple[list[LandmarkSpot], dict]:
    """The spots for the points of ``collection`` (osm_service
    ``landmarks``) that lie on the terrain, and counts of what was kept and
    left out and why."""
    import numpy as np

    stats: dict[str, int] = {}

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    spots: list[LandmarkSpot] = []
    features = (collection or {}).get("features") or []
    if not features or transformer is None:
        return spots, stats
    for feature in features:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        if geom.get("type") != "Point":
            continue
        kind, reason = landmark_kind(props, forest_furniture)
        if kind is None:
            if reason != "hunting_stand":       # forest_furniture's, not left out
                count(f"skipped_{reason}")
            continue
        lon, lat = geom["coordinates"][:2]
        xs, zs = transformer.wgs84_to_local_arrays(np.array([lon]), np.array([lat]))
        x, z = float(xs[0]), float(zs[0])
        if not (0.0 <= x <= bounds[0] and 0.0 <= z <= bounds[1]):
            count("off_terrain")
            continue
        osm_id = int(props.get("osm_id") or 0)
        if kind == "control_tower":
            prefab = "ControlTower_01"
        elif kind == "tower":
            prefab = tower_prefab(props.get("height"))
        elif kind == "spring":
            prefab = "Spring_01"
        else:
            prefab = LANDMARK_STONES[osm_id % len(LANDMARK_STONES)]
        spots.append(LandmarkSpot(
            kind=kind, prefab=prefab, osm_id=osm_id,
            osm_type=props.get("osm_type") or "node", x=x, z=z,
            yaw=_yaw(osm_id), name=props.get("name") or "",
        ))
    return spots, stats


def footprint(spot: LandmarkSpot, grow_m: float = 0.0):
    """The spot's measured box on the ground (shapely Polygon, local
    metres), rotated by its yaw, grown by ``grow_m``."""
    from shapely import affinity
    from shapely.geometry import box

    p = LANDMARK_PREFABS[spot.prefab]
    hx, hz = p.size_x / 2.0 + grow_m, p.size_z / 2.0 + grow_m
    local = box(p.centre_x - hx, p.centre_z - hz, p.centre_x + hx, p.centre_z + hz)
    # Yaw is the compass bearing of local +Z, clockwise (contract 11.12 /
    # the footprint probe): a clockwise turn in (east, north).
    turned = affinity.rotate(local, -spot.yaw, origin=(0.0, 0.0))
    return affinity.translate(turned, spot.x, spot.z)


def keep_off_taken_ground(
    spots: list[LandmarkSpot], taken: list, stats: dict,
) -> list[LandmarkSpot]:
    """The spots whose footprint (grown by ``LANDMARK_CLEARANCE_M``) reaches
    none of ``taken`` (shapely geometries in local metres: buildings, roads
    as built, water). The others are counted as ``on_taken_ground``."""
    if not spots or not taken:
        return list(spots)
    from shapely.strtree import STRtree

    index = STRtree(taken)
    kept = []
    for spot in spots:
        shape = footprint(spot, LANDMARK_CLEARANCE_M)
        if len(index.query(shape, predicate="intersects")):
            stats["on_taken_ground"] = stats.get("on_taken_ground", 0) + 1
            continue
        kept.append(spot)
    return kept


def landmark_entities(spots: list[LandmarkSpot], heights) -> list[dict]:
    """``{"path", "guid", "cls", "coords", "yaw", "spot"}`` per spot.
    ``heights`` (``TerrainHeights``) gives an absolute-Y prefab its altitude;
    without it no absolute-Y prefab is placed."""
    import numpy as np

    out = []
    for spot in spots:
        p = LANDMARK_PREFABS[spot.prefab]
        if p.relative_y:
            y = 0.0
        elif spot.kind == "spring":
            # Set into the ground at its origin, as the base game's springs.
            if heights is None:
                continue
            y = float(heights.at(np.array([spot.x]), np.array([spot.z]))[0]) - LANDMARK_SPRING_SINK_M
            if not math.isfinite(y):
                continue
        else:
            if heights is None:
                continue
            # The lowest ground under the box, so no leg stands in the air
            # on a slope; the foundation below the origin takes up the rest.
            xs, zs = footprint(spot).exterior.coords.xy
            ground = heights.at(np.append(np.asarray(xs), spot.x),
                                np.append(np.asarray(zs), spot.z))
            y = float(np.min(ground))
            if not math.isfinite(y):
                continue
        out.append({
            "path": p.path, "guid": p.guid, "cls": p.cls,
            "coords": (spot.x, y, spot.z), "yaw": spot.yaw, "spot": spot,
        })
    return out
