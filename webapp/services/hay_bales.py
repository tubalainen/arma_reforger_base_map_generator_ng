"""#481 B: hay bales in rows on cut stubble fields (config.hay_bales).

Which fields: a cut field (services.crop_stage) gets bales when a second
per-field draw falls below BALE_FIELD_SHARE; a third draw picks round or
square. Where: rows along the field's long side, inside the field less
BALE_EDGE_INSET_M, off the keep-out ground (roads with their ditches,
buildings, water). Everything is seeded by the field's key, so the same
input gives the same bales and a field keeps its bales whatever else is on
the map.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from config.hay_bales import (
    BALE_KINDS,
    BALE_EDGE_INSET_M,
    BALE_FIELD_SHARE,
    BALE_JITTER_M,
    BALE_MAX_PER_FIELD,
    BALE_MAX_TOTAL,
    BALE_MIN_FIELD_M2,
    BALE_PREFABS,
    BALE_ROW_SPACING_M,
    BALE_SEED,
    BALE_SPACING_M,
    BALE_YAW_JITTER_DEG,
)

ROUND, SQUARE = "round", "square"


@dataclass(frozen=True)
class BaleSpot:
    prefab: str
    x: float
    z: float
    yaw: float
    field: str


def _draw(key: str, what: str) -> float:
    digest = hashlib.sha256(f"{BALE_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def has_bales(key: str, share: float = BALE_FIELD_SHARE) -> bool:
    """Whether a cut field with this key gets bales."""
    return _draw(key, "field") < share


def bale_kind(key: str) -> str:
    """The bale of this field, drawn from ``BALE_KINDS`` (round or square)."""
    kinds = tuple(BALE_KINDS)
    return kinds[min(int(_draw(key, "kind") * len(kinds)), len(kinds) - 1)]


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(
        hashlib.sha256(f"{BALE_SEED}:rows:{key}".encode()).digest()[:8], "little"))


def footprint(spot: BaleSpot, grow_m: float = 0.0):
    """The bale's measured box on the ground (shapely Polygon, local metres),
    rotated by its yaw (the compass bearing of local +Z, clockwise)."""
    from shapely import affinity
    from shapely.geometry import box

    p = BALE_PREFABS[spot.prefab]
    hx, hz = p.size_x / 2.0 + grow_m, p.size_z / 2.0 + grow_m
    local = box(p.centre_x - hx, p.centre_z - hz, p.centre_x + hx, p.centre_z + hz)
    return affinity.translate(affinity.rotate(local, -spot.yaw, origin=(0.0, 0.0)), spot.x, spot.z)


def _row_bearing(poly) -> float:
    """The compass bearing (degrees, 0..180) of the field's long side, from
    its minimum rotated rectangle."""
    rect = poly.minimum_rotated_rectangle
    xs, zs = rect.exterior.coords.xy
    edges = [(xs[i + 1] - xs[i], zs[i + 1] - zs[i]) for i in range(2)]
    dx, dz = max(edges, key=lambda e: math.hypot(*e))
    return math.degrees(math.atan2(dx, dz)) % 180.0


def plan_field(key: str, poly, keep_out=None, prefab: str | None = None) -> list[BaleSpot]:
    """The bales of one field: ``poly`` (shapely, local metres) less the
    inset and ``keep_out`` (one shapely geometry or None)."""
    prefab = prefab or bale_kind(key)
    inner = poly.buffer(-BALE_EDGE_INSET_M)
    if keep_out is not None and not keep_out.is_empty:
        inner = inner.difference(keep_out)
    if inner.is_empty or inner.area < BALE_MIN_FIELD_M2:
        return []
    from shapely.prepared import prep

    bearing = _row_bearing(poly)
    b = math.radians(bearing)
    along = np.array([math.sin(b), math.cos(b)])      # (east, north) of the row
    across = np.array([along[1], -along[0]])
    cx, cz = inner.centroid.x, inner.centroid.y
    reach = math.hypot(*(np.array(inner.bounds[2:]) - np.array(inner.bounds[:2])))
    rng = _rng(key)
    offset = rng.uniform(0, BALE_ROW_SPACING_M), rng.uniform(0, BALE_SPACING_M)
    rows = np.arange(-reach, reach, BALE_ROW_SPACING_M) + offset[0]
    steps = np.arange(-reach, reach, BALE_SPACING_M) + offset[1]
    p = BALE_PREFABS[prefab]
    inside = prep(inner)
    spots = []
    for r in rows:
        for s in steps:
            jitter = rng.uniform(-BALE_JITTER_M, BALE_JITTER_M, 2)
            x, z = np.array([cx, cz]) + across * (r + jitter[0] * 0.3) + along * (s + jitter[1])
            yaw = (bearing + p.yaw_to_row + rng.uniform(-BALE_YAW_JITTER_DEG, BALE_YAW_JITTER_DEG)) % 360.0
            spot = BaleSpot(prefab, float(x), float(z), round(float(yaw), 2), key)
            if inside.contains(footprint(spot)):
                spots.append(spot)
    if len(spots) > BALE_MAX_PER_FIELD:
        keep = np.sort(rng.choice(len(spots), BALE_MAX_PER_FIELD, replace=False))
        spots = [spots[i] for i in keep]
    return spots


def plan_bales(fields, keep_out=None, stats: dict | None = None) -> list[BaleSpot]:
    """Bales on every field of ``fields`` that has them: ``(key, poly)`` per
    cut field (local metres). ``keep_out``: shapely geometries no bale may
    reach (already grown by their clearance). Counts go into ``stats``."""
    stats = stats if stats is not None else {}
    stats.update({"cut_fields": 0, "fields_with_bales": 0, "bales": 0, "capped": 0,
                  "round_fields": 0, "square_fields": 0})
    index = None
    if keep_out:
        from shapely.strtree import STRtree

        keep_out = [g for g in keep_out if g is not None and not g.is_empty]
        index = STRtree(keep_out) if keep_out else None
    out: list[BaleSpot] = []
    for key, poly in sorted(fields, key=lambda f: f[0]):
        stats["cut_fields"] += 1
        if poly is None or poly.is_empty or not has_bales(key):
            continue
        near = None
        if index is not None:
            from shapely import union_all

            # Only what reaches into the field: a long road's box covers
            # many fields the road never touches, and joining its whole
            # outline into every one of them was most of the layer on a
            # large map (55 s of a 16 km export). The field is cut the same;
            # its bales can differ in their last bits, the join being another.
            hits = [keep_out[i] for i in index.query(poly, predicate="intersects")]
            near = union_all(hits) if hits else None
        spots = plan_field(key, poly, near)
        if not spots:
            continue
        if len(out) + len(spots) > BALE_MAX_TOTAL:
            stats["capped"] += 1
            continue
        out += spots
        stats["fields_with_bales"] += 1
        stats[f"{spots[0].prefab}_fields"] += 1
    stats["bales"] = len(out)
    return out


def bale_entities(spots: list[BaleSpot], heights=None) -> list[dict]:
    """``{"path", "guid", "cls", "coords", "yaw", "spot"}`` per bale. A
    RELATIVE_Y prefab is written at y 0 (on the ground); an absolute one
    with its bottom on the lowest ground under its box, which ``heights``
    gives, so no corner hangs in the air on a slope."""
    out = []
    for spot in spots:
        p = BALE_PREFABS[spot.prefab]
        if p.relative_y:
            y = 0.0
        else:
            if heights is None:
                continue
            xs, zs = footprint(spot).exterior.coords.xy
            y = float(np.min(heights.at(np.append(np.asarray(xs), spot.x),
                                        np.append(np.asarray(zs), spot.z)))) + p.origin_above_bottom
            if not math.isfinite(y):
                continue
        out.append({"path": p.path, "guid": p.guid, "cls": p.cls,
                    "coords": (spot.x, y, spot.z), "yaw": spot.yaw, "spot": spot})
    return out
