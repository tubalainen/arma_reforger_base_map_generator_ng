"""#450/#481: the crop varied between fields.

The base game has two crop plants: standing wheat (Crop_Field_01,
``cp_wheat_01``, 0.6 m + up to 0.3 m) and cut stubble (Crop_Field_02,
``cp_wheat_cut_01``, 0.2 m). The engine draws a surface's plants in proportion
to its layer weight, so the weight sets how tall and dense a field stands.

Owner decisions: each cereal, oilseed or pulse field is cut stubble
(CROP_CUT_SHARE, 2026-12-13), medium standing wheat (CROP_MEDIUM_SHARE,
painted at CROP_MEDIUM_WEIGHT) or tall standing wheat (the rest, full weight;
2026-12-14). One draw per field, from a sha256 of its key, decides it, so the
same input gives the same map and neighbours differ. Row crops stay stubble
(the row_crop surface) as before.

A cut field is painted as the row_crop surface and a medium one carries
``CROP_HEIGHT_TAG: "medium"``. Nothing else changes: the features keep their
types for every other reader, only the copies the masks rasterise are retyped.
"""
from __future__ import annotations

import hashlib

from config.surfaces import (
    CROP_CUT_SHARE,
    CROP_HEIGHT_TAG,
    CROP_MEDIUM_SHARE,
    CROP_STAGE_SEED,
)

TALL, MEDIUM, CUT = "tall", "medium", "cut"

# A field's key as it was in the fetched (lon/lat) data. The masks are drawn
# from a copy projected into the terrain's CRS, where an outline's mean is a
# different number: stamped before the projection (with_field_keys), the key
# is the same in the masks as in the project generator, which places the hay
# bales (#481) on the fields the masks paint as cut.
FIELD_KEY_PROP = "field_key"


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
    if props.get(FIELD_KEY_PROP):
        return str(props[FIELD_KEY_PROP])
    for key in ("osm_id", "id"):
        if props.get(key) not in (None, ""):
            return f"{key}:{props[key]}"
    mean = _ring_mean(feature.get("geometry") or {})
    return "at:" + ("none" if mean is None else f"{mean[0]:.6f},{mean[1]:.6f}")


def field_draw(feature: dict) -> float:
    """The field's one uniform number in [0, 1): a sha256 of its key."""
    digest = hashlib.sha256(f"{CROP_STAGE_SEED}:{field_key(feature)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def stage(feature: dict, cut_share: float = CROP_CUT_SHARE,
          medium_share: float = CROP_MEDIUM_SHARE) -> str:
    """``"cut"``, ``"medium"`` or ``"tall"`` for this field."""
    u = field_draw(feature)
    if u < cut_share:
        return CUT
    if u < cut_share + medium_share:
        return MEDIUM
    return TALL


def is_cut(feature: dict, share: float = CROP_CUT_SHARE) -> bool:
    """Whether this field is cut stubble."""
    return field_draw(feature) < share


def staged(collection: dict | None, retype: dict[str, str]) -> tuple[dict | None, dict[str, int]]:
    """``collection`` with every cut field of a type in ``retype`` given the
    type it maps to, and every medium one tagged; everything else as it was.
    Returns the copy and how many fields are tall, medium and cut."""
    counts = {TALL: 0, MEDIUM: 0, CUT: 0}
    if not collection or not collection.get("features"):
        return collection, counts
    out = []
    for f in collection["features"]:
        t = (f.get("properties") or {}).get("type")
        if t in retype:
            s = stage(f)
            counts[s] += 1
            if s == CUT:
                f = {**f, "properties": {**f["properties"], "type": retype[t]}}
            elif s == MEDIUM:
                f = {**f, "properties": {**f["properties"], CROP_HEIGHT_TAG: MEDIUM}}
        out.append(f)
    return {**collection, "features": out}, counts


def with_field_keys(collection: dict | None) -> dict | None:
    """``collection`` with each feature's key (field_key) stamped in its
    properties, so a projected copy keeps the key its lon/lat outline has.
    The features given are not changed."""
    if not collection or not collection.get("features"):
        return collection
    return {**collection, "features": [
        {**f, "properties": {**(f.get("properties") or {}), FIELD_KEY_PROP: field_key(f)}}
        for f in collection["features"]
    ]}
