"""Swedish power lines from Lantmäteriet Topografi 50, bundled in the image (#370).

Topografi 50 Nedladdning, vektor is CC0, but it is delivered only as a
Geotorget order, which a free API account cannot read through an API. The
theme file is therefore downloaded once by hand and reduced by
``webapp/scripts/build_topografi50_power.py`` to
``webapp/data/topografi50_power_lines.json.gz`` (provenance inside the file
and in ``webapp/data/README.md``). No credentials, no network: a map reads
its own box from that file.

Layer ``ledningslinje``, by ``objekttypnr``: 1702 Kraftledning stam (usually
> 200 kV), 1703 Kraftledning region (25-200 kV), 1704 Kraftledning
fördelning (6-24 kV, only inside the mountain coverage area). The product
has no voltage figure and no masts: the class comes from the type
(``config.power_lines.TOPOGRAFI_TYPES``) and poles are filled at the vanilla
span. Where two lines run closer than 40 m the product keeps only the
higher-voltage one, so one Topografi line may stand for two.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
from pathlib import Path

from config.power_lines import TOPOGRAFI_TYPES

logger = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent.parent.parent / "data" / "topografi50_power_lines.json.gz"

_lock = threading.Lock()
_cache: dict = {}


def _decode(row: list):
    """``(objekttypnr, [(x, y), ...])`` from one stored row (EPSG:3006,
    first vertex absolute, the rest as differences)."""
    nr, x, y = row[0], row[1], row[2]
    pts = [(x, y)]
    for i in range(3, len(row) - 1, 2):
        x += row[i]
        y += row[i + 1]
        pts.append((x, y))
    return nr, pts


def load(path: Path = DATA) -> dict:
    """The bundled file, parsed once per process: ``{"provenance", "lines":
    [(nr, LineString)], "tree": STRtree}``. Raises when it is missing or
    unreadable."""
    from shapely import STRtree
    from shapely.geometry import LineString

    key = str(path)
    with _lock:
        if key in _cache:
            return _cache[key]
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("crs") != "EPSG:3006":
            raise RuntimeError("Topografi 50 file is not in EPSG:3006")
        lines = []
        for row in data.get("lines") or []:
            nr, pts = _decode(row)
            if nr in TOPOGRAFI_TYPES and len(pts) >= 2:
                lines.append((nr, LineString(pts)))
        loaded = {"provenance": data.get("provenance") or {}, "lines": lines,
                  "tree": STRtree([g for _, g in lines])}
        _cache[key] = loaded
        return loaded


def read_lines(bbox: dict, path: Path = DATA) -> list:
    """The Topografi power lines crossing ``bbox`` (WGS84) as OSM-like
    features: whole lines, as NVE's are (the planner clips them to the map)."""
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    data = load(path)
    to_tm = Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:3006", "EPSG:4326", always_xy=True)
    xs, ys = to_tm.transform([bbox["west"], bbox["east"], bbox["west"], bbox["east"]],
                             [bbox["south"], bbox["south"], bbox["north"], bbox["north"]])
    area = box(min(xs), min(ys), max(xs), max(ys))
    out = []
    for i in sorted(int(k) for k in data["tree"].query(area)):
        nr, g = data["lines"][i]
        if not g.intersects(area):
            continue
        kind = TOPOGRAFI_TYPES[nr]
        w = transform(lambda x, y, z=None: to_wgs.transform(x, y), g)
        coords = [[float(x), float(y)] for x, y in w.coords]
        out.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "power": "line", "voltage": str(kind["voltage"]), "cables": str(kind["cables"]),
                "national_source": "lantmateriet", "lm_objekttypnr": nr,
                "osm_id": None, "supports": [False] * len(coords),
            },
        })
    return out


async def fetch_topografi(bbox: dict, path: Path = DATA) -> tuple[list, dict]:
    """``(features, status)`` from the bundled file, read off the event
    loop. Raises when the file is missing or unreadable."""
    import asyncio

    feats = await asyncio.to_thread(read_lines, bbox, path)
    prov = load(path).get("provenance") or {}
    return feats, {"fetched": True, "ways": len(feats), "version": str(prov.get("version", ""))}
