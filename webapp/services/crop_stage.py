"""#450: the crop varied between fields.

The base game has two crop plants: standing wheat (Crop_Field_01,
``cp_wheat_01``, 0.6 m + up to 0.3 m) and cut stubble (Crop_Field_02,
``cp_wheat_cut_01``, 0.2 m). Owner, 2026-12-13: each cereal, oilseed or
pulse field is one or the other, CROP_CUT_SHARE of them cut, chosen per field
so the same input gives the same map and neighbours differ. Row crops stay
stubble (the row_crop surface) as before; the crop code still only decides
crop against row crop.

A cut field is painted as the row_crop surface. Nothing else changes: the
features keep their types for every other reader, only the copies the masks
rasterise are retyped.
"""
from __future__ import annotations

import hashlib

from config.surfaces import CROP_CUT_SHARE, CROP_STAGE_SEED


def _ring_mean(geometry: dict) -> tuple[float, float] | None:
    coords = geometry.get("coordinates") or []
    if geometry.get("type") == "MultiPolygon":
        coords = coords[0] if coords else []
    ring = coords[0] if coords else []
    if not ring:
        return None
    return (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))


def field_key(feature: dict) -> str:
    """What a field is known by: its OSM or Lantmäteriet id, else where its
    outline lies (Jordbruksverket's parcels carry no id of their own)."""
    props = feature.get("properties") or {}
    for key in ("osm_id", "id"):
        if props.get(key) not in (None, ""):
            return f"{key}:{props[key]}"
    mean = _ring_mean(feature.get("geometry") or {})
    return "at:" + ("none" if mean is None else f"{mean[0]:.6f},{mean[1]:.6f}")


def is_cut(feature: dict, share: float = CROP_CUT_SHARE) -> bool:
    """Whether this field is cut stubble: a sha256 of its key, below ``share``."""
    digest = hashlib.sha256(f"{CROP_STAGE_SEED}:{field_key(feature)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64) < share


def staged(collection: dict | None, retype: dict[str, str]) -> tuple[dict | None, int, int]:
    """``collection`` with every cut field of a type in ``retype`` given the
    type it maps to; the standing ones and everything else as they were.
    Returns the copy and how many fields stand and how many are cut."""
    if not collection or not collection.get("features"):
        return collection, 0, 0
    out, standing, cut = [], 0, 0
    for f in collection["features"]:
        t = (f.get("properties") or {}).get("type")
        if t in retype:
            if is_cut(f):
                f = {**f, "properties": {**f["properties"], "type": retype[t]}}
                cut += 1
            else:
                standing += 1
        out.append(f)
    return {**collection, "features": out}, standing, cut
