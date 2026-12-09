"""National power-line data that fills OpenStreetMap's gaps (#370, step 3).

OpenStreetMap wins where both have a line (``services.power_lines`` drops a
national line within ``config.power_lines.NATIONAL_GAP_BUFFER_M`` of an OSM
one); a national line only fills where OSM has none. Every source fails on
its own: a warning, a degraded-run note, and the map goes on with OSM alone.

Sources:

* Norway, NVE ``Nettanlegg4`` (open, no key): the overhead lines of the
  transmission, regional and distribution grids, with their voltage, and the
  masts and poles. A line vertex on a mast is a support, so the planner
  stands its poles there as it does on OSM's.
* Sweden, Lantmäteriet Topografi 50 (CC0), from the project's Geotorget
  order (``services.lantmateriet.topografi_power``). Without an order id
  Swedish maps use OSM alone, which is not a degraded run (#370).

Each feature comes out as an OSM-like power line (``power=line``, a
``voltage`` in volts, ``supports``), with ``national_source`` naming where it is from (OSM's own tags never
set that key).
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Optional

from config.power_lines import NVE_DEFAULT_V, NVE_LAYERS, NVE_MAST_LAYER, NVE_MAST_SNAP_M, NVE_QUERY_URL

logger = logging.getLogger(__name__)

PAGE = 2000            # the service's maxRecordCount
TIMEOUT_S = 60.0
MAX_PAGES = 50


async def _query_layer(client, layer: int, bbox: dict) -> list:
    """Every feature of one NVE layer in ``bbox`` (GeoJSON, WGS84)."""
    out: list = []
    offset = 0
    for _ in range(MAX_PAGES):
        params = {
            "where": "1=1",
            "geometry": f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}",
            "geometryType": "esriGeometryEnvelope", "inSR": "4326", "outSR": "4326",
            "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "f": "geojson",
            "resultOffset": str(offset), "resultRecordCount": str(PAGE),
            "orderByFields": "objectid",
        }
        r = await client.get(NVE_QUERY_URL.format(layer=layer), params=params)
        r.raise_for_status()
        j = r.json()
        if "features" not in j:
            # An ArcGIS error comes back as 200 with {"error": ...}.
            raise RuntimeError("NVE answered without features")
        feats = j.get("features") or []
        out.extend(feats)
        more = j.get("exceededTransferLimit") or (j.get("properties") or {}).get("exceededTransferLimit")
        if not more or not feats:
            return out
        offset += len(feats)
    # More pages than any map needs: never pass a part off as the whole.
    raise RuntimeError("NVE paging did not end")


def _metres(lat: float):
    kx = math.cos(math.radians(lat)) * 111_320.0
    return lambda a, b: math.hypot((a[0] - b[0]) * kx, (a[1] - b[1]) * 111_320.0)


def nve_features(layers: dict, masts: list) -> list:
    """NVE line features (``{layer: [GeoJSON feature]}``) and mast points as
    OSM-like power lines. A vertex within ``NVE_MAST_SNAP_M`` of a mast is a
    support; a line without a voltage takes its grid level's usual one."""
    pts = [tuple(m["geometry"]["coordinates"][:2]) for m in masts
           if (m.get("geometry") or {}).get("type") == "Point"]
    grid = {}
    for p in pts:
        grid.setdefault((round(p[0] * 2000), round(p[1] * 4000)), []).append(p)

    def on_mast(v, dist) -> bool:
        gx, gy = round(v[0] * 2000), round(v[1] * 4000)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for p in grid.get((gx + dx, gy + dy), ()):
                    if dist(v, p) <= NVE_MAST_SNAP_M:
                        return True
        return False

    out = []
    for layer, feats in sorted(layers.items()):
        for f in feats:
            g = f.get("geometry") or {}
            props = f.get("properties") or {}
            if g.get("type") == "LineString":
                parts = [g.get("coordinates") or []]
            elif g.get("type") == "MultiLineString":
                parts = g.get("coordinates") or []
            else:
                continue
            kv = props.get("spenning_kv")
            try:
                volts = int(float(kv) * 1000) if kv not in (None, "") and float(kv) > 0 else None
            except (TypeError, ValueError):
                volts = None
            volts = volts or NVE_DEFAULT_V[layer]
            for coords in parts:
                coords = [list(c[:2]) for c in coords]
                if len(coords) < 2:
                    continue
                dist = _metres(coords[0][1])
                out.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "power": "line", "voltage": str(volts), "national_source": "nve",
                        "nve_layer": NVE_LAYERS[layer], "osm_id": None,
                        "supports": [on_mast(c, dist) for c in coords],
                    },
                })
    return out


async def fetch_nve(bbox: dict) -> tuple[list, dict]:
    """``(features, status)`` from NVE. Raises on any failed request: the
    caller turns that into a warning and OSM alone."""
    import httpx

    async with httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=True) as client:
        results = await asyncio.gather(*(_query_layer(client, layer, bbox)
                                         for layer in (*NVE_LAYERS, NVE_MAST_LAYER)))
    layers = dict(zip(NVE_LAYERS, results[:-1]))
    masts = results[-1]
    feats = nve_features(layers, masts)
    return feats, {"fetched": True, "ways": len(feats), "masts": len(masts)}


async def fetch_national_power(bbox: dict, countries, job=None) -> tuple[list, dict]:
    """``(features, sources)`` for the national sources of ``countries``.
    ``sources`` is ``{name: {"fetched": bool, ...}}`` for the manifest. Never
    raises."""
    from services.degraded_run import mark

    countries = set(countries or [])
    feats: list = []
    sources: dict = {}
    if "NO" in countries:
        try:
            got, status = await fetch_nve(bbox)
            feats += got
            sources["nve"] = status
            if job is not None:
                job.add_log(f"NVE: {status['ways']} power line(s) and {status['masts']} mast(s) "
                            "to fill OpenStreetMap's gaps")
        except Exception:  # noqa: BLE001 - a national source must never cost the map
            logger.warning("NVE power lines could not be fetched; OSM only", exc_info=True)
            sources["nve"] = {"fetched": False, "reason": "request failed"}
            mark(job, "power_nve_unavailable")
    if "SE" in countries:
        from services.lantmateriet.topografi_power import (
            DELIVERY_GONE_HELP, DeliveryGone, NotConfigured, NotSetUp, fetch_topografi)

        progress = (lambda msg: job.add_log(msg)) if job is not None else None
        try:
            got, status = await fetch_topografi(bbox, progress)
            feats += got
            sources["lantmateriet"] = status
            if job is not None and status.get("fetched"):
                job.add_log(f"Lantmäteriet Topografi 50: {status['ways']} power line(s) "
                            "to fill OpenStreetMap's gaps")
            elif not status.get("fetched"):
                logger.warning("Topografi 50 order does not cover this map; OSM only")
        except NotConfigured:
            # No order configured: Sweden has no source, which is not a
            # degraded run (#370).
            logger.info("No Topografi 50 order configured; Swedish power lines are OpenStreetMap's")
        except NotSetUp:
            # A missing setup, not a failure: each user orders Topografi 50
            # on their own Lantmäteriet account.
            msg = ("Topografi 50 is not ordered on this Lantmäteriet account, or the API user has "
                   "no access to Geotorget Nedladdning; Swedish power lines are OpenStreetMap's")
            logger.warning(msg)
            if job is not None:
                job.add_log(msg, "warning")
            sources["lantmateriet"] = {"fetched": False, "reason": "not ordered on this account"}
        except DeliveryGone:
            # The user has to start a new delivery: a setup step, not a failure.
            logger.warning(DELIVERY_GONE_HELP)
            if job is not None:
                job.add_log(DELIVERY_GONE_HELP, "warning")
            sources["lantmateriet"] = {"fetched": False, "reason": "delivery expired"}
        except Exception as e:  # noqa: BLE001 - a national source must never cost the map
            logger.warning(f"Topografi 50 power lines could not be read ({type(e).__name__}); OSM only")
            sources["lantmateriet"] = {"fetched": False, "reason": "request failed"}
            mark(job, "power_topografi_unavailable")
    return feats, sources
