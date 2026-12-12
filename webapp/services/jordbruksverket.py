"""
Jordbruksverket field blocks, crop parcels and meadow inventory for Swedish maps (#394, G1).

Fetcher only: it hands GeoJSON features with normalised properties to the crop surfaces (C2),
which decide what each group looks like. Nothing in the pipeline calls it yet.

House rules:
- Never raises. Every failure is a warning; ``None`` when nothing came back.
- 200 OK + valid JSON is not enough: an answer counts only as a ``FeatureCollection`` with a
  ``features`` list and a ``numberMatched`` that the features account for (GeoServer's own
  count, its liveness signal). A cut answer is rejected, never passed off as the whole.
- Flaky upstream: all layers once in parallel, then one serial retry sweep over the failed
  ones, all under a watchdog.
- A failed layer is a degraded run (``fields_sjv_unavailable`` / ``fields_sjv_partial``).
  An area with no farmland is a clean run with empty lists.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from typing import Optional

from config.jordbruksverket import (
    CROP_GROUP_BY_CODE,
    GRASS_CROP_GROUPS,
    SJV_LAND_TYPES,
    SJV_LAYERS,
    SJV_MAX_FEATURES,
    SJV_TIMEOUT_S,
    SJV_WATCHDOG_S,
    SJV_WFS_URL,
)

logger = logging.getLogger(__name__)

_CRS84 = "urn:ogc:def:crs:OGC:1.3:CRS84"


class SjvBadAnswer(RuntimeError):
    """The service answered, but not with a usable feature collection."""


def _params(type_name: str, bbox: dict) -> dict:
    return {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": type_name,
        "outputFormat": "application/json",
        "srsName": _CRS84,
        # CRS84 is lon/lat, so no axis-order guessing.
        "bbox": f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']},{_CRS84}",
        "count": str(SJV_MAX_FEATURES),
    }


def check_answer(j) -> list:
    """The features of a usable answer; ``SjvBadAnswer`` otherwise."""
    if not isinstance(j, dict) or j.get("type") != "FeatureCollection":
        raise SjvBadAnswer("not a FeatureCollection")
    feats = j.get("features")
    if not isinstance(feats, list):
        raise SjvBadAnswer("no features list")
    matched = j.get("numberMatched", j.get("totalFeatures"))
    if not isinstance(matched, int):
        # GeoServer always counts; an answer without a count is not the service.
        raise SjvBadAnswer("no numberMatched")
    if matched > len(feats):
        raise SjvBadAnswer(f"cut answer: {len(feats)} of {matched}")
    return feats


async def _query_layer(client, type_name: str, bbox: dict) -> list:
    r = await client.get(SJV_WFS_URL, params=_params(type_name, bbox))
    r.raise_for_status()
    return check_answer(r.json())


def crop_group(code) -> str:
    """Crop group for a ``grdkod_mar`` value; ``"unknown"`` for anything not in the list."""
    try:
        return CROP_GROUP_BY_CODE.get(int(code), "unknown")
    except (TypeError, ValueError):
        return "unknown"


def _polygonal(f) -> bool:
    g = f.get("geometry") or {}
    return g.get("type") in ("Polygon", "MultiPolygon") and bool(g.get("coordinates"))


def normalise(raw: dict) -> dict:
    """``{"block"|"parcel"|"meadow": [feature]}`` with our property names, plus counts.

    Raw properties stay under ``sjv`` for the manifest and later debugging.
    """
    out: dict = {"block": [], "parcel": [], "meadow": []}
    unknown_codes: Counter = Counter()
    unknown_land: Counter = Counter()
    for f in raw.get("block") or []:
        if not _polygonal(f):
            continue
        p = f.get("properties") or {}
        land = SJV_LAND_TYPES.get(p.get("agoslag"), "unknown")
        if land == "unknown":
            unknown_land[str(p.get("agoslag"))] += 1
        out["block"].append({"type": "Feature", "geometry": f["geometry"],
                             "properties": {"land_type": land, "block_id": p.get("blockid"),
                                            "year": p.get("arslager"), "sjv": p}})
    for f in raw.get("parcel") or []:
        if not _polygonal(f):
            continue
        p = f.get("properties") or {}
        code = p.get("grdkod_mar")
        group = crop_group(code)
        if group == "unknown":
            unknown_codes[str(code)] += 1
        out["parcel"].append({"type": "Feature", "geometry": f["geometry"],
                              "properties": {"crop_code": code, "crop_group": group,
                                             "grass": group in GRASS_CROP_GROUPS,
                                             "block_id": p.get("blockid"),
                                             "year": p.get("arslager"), "sjv": p}})
    for f in raw.get("meadow") or []:
        if not _polygonal(f):
            continue
        p = f.get("properties") or {}
        out["meadow"].append({"type": "Feature", "geometry": f["geometry"],
                              "properties": {"habitat": p.get("namn"), "sjv": p}})
    out["counts"] = {k: len(out[k]) for k in ("block", "parcel", "meadow")}
    out["unknown_crop_codes"] = dict(unknown_codes)
    out["unknown_land_types"] = dict(unknown_land)
    return out


async def _fetch_raw(bbox: dict, client=None) -> tuple[dict, list]:
    """``({layer: features}, failed_layers)``: parallel once, then a serial retry sweep."""
    import httpx

    async def run(c) -> tuple[dict, list]:
        names = list(SJV_LAYERS)
        first = await asyncio.gather(*(_query_layer(c, SJV_LAYERS[n], bbox) for n in names),
                                     return_exceptions=True)
        got: dict = {}
        failed: list = []
        for n, res in zip(names, first):
            if isinstance(res, BaseException):
                logger.info(f"Jordbruksverket {n}: first attempt failed ({type(res).__name__})")
                failed.append(n)
            else:
                got[n] = res
        still: list = []
        for n in failed:
            try:
                got[n] = await _query_layer(c, SJV_LAYERS[n], bbox)
            except Exception as e:  # noqa: BLE001 - a national source must never cost the map
                logger.warning(f"Jordbruksverket {n} could not be fetched ({type(e).__name__})")
                still.append(n)
        return got, still

    if client is not None:
        return await run(client)
    async with httpx.AsyncClient(timeout=SJV_TIMEOUT_S, follow_redirects=True) as c:
        return await run(c)


async def fetch_sjv_fields(bbox: dict, job=None, client=None) -> Optional[dict]:
    """Field blocks, crop parcels and meadows inside ``bbox`` (WGS84 west/south/east/north).

    Returns :func:`normalise`'s dict with ``status`` added, or ``None`` when every layer
    failed. Never raises.
    """
    from services.degraded_run import mark

    try:
        raw, failed = await asyncio.wait_for(_fetch_raw(bbox, client), SJV_WATCHDOG_S)
    except Exception as e:  # noqa: BLE001 - includes the watchdog's TimeoutError
        logger.warning(f"Jordbruksverket fields could not be fetched ({type(e).__name__})")
        mark(job, "fields_sjv_unavailable")
        return None
    if not raw:
        mark(job, "fields_sjv_unavailable")
        return None
    out = normalise(raw)
    out["status"] = {"fetched": True, "failed_layers": failed}
    if failed:
        mark(job, "fields_sjv_partial")
    if out["unknown_crop_codes"]:
        # Not a degradation: the field still exists, it just gets the default look.
        logger.info(f"Jordbruksverket crop codes not in the list: {out['unknown_crop_codes']}")
    if job is not None and hasattr(job, "add_log"):
        c = out["counts"]
        job.add_log(f"Jordbruksverket: {c['block']} field block(s), {c['parcel']} crop "
                    f"parcel(s), {c['meadow']} meadow(s)")
    return out
