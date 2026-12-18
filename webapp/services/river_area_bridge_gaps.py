"""River areas split at a bridge, joined under it (#623).

A river drawn only as an area is often mapped in pieces that stop at a
bridge: on SE_59N_15E (v1.49.0) the river under T 691 at local (2242, 3398)
is two Hydrografi polygons (and their Marktäcke copies) 17 m apart, with no
line through the gap. Each piece then got its own centre line (#602), its own
carve and its own water, the short one as a lake, and the bed under the deck
stayed dry. Where Svartån's area runs on unbroken under road 204, one line,
one carve and one water body pass under the deck.

:func:`join_area_gaps_under_bridges` closes such a gap after the centre
lines are drawn: two pieces of flowing area (``FLOWING_AREA_TYPES``) at most
``BRIDGE_AREA_GAP_MAX_M`` apart, whose gap a mapped bridge way crosses near
its middle, are joined by a river line across the gap, from the end of the
line through one piece to the end of the line through the other. The line
carve cuts the channel under the deck and the river's water runs through it.
Pieces no bridge crosses, a river piece and a lake, and an unbroken area are
left alone.

The areas themselves are not joined. Filled into one area, the river above
T 691 (a flat piece, carved to one level and given a Lake Generator) and the
river below it (which falls) had no single level: the joined area was carved
as a sloping river, its water the line's ribbon alone, and the flat piece's
basin went dry beside it (round 1, 2026-12-18: about 660 m2 dry, ground
0.39 m over the water at (2263, 3482)).
"""

from __future__ import annotations

import logging
from typing import Optional

import shapely
from shapely.geometry import mapping, shape

from config.bridges import (
    BRIDGE_AREA_GAP_FACE_M,
    BRIDGE_AREA_GAP_MAX_M,
    BRIDGE_AREA_GAP_REACH_M,
)

logger = logging.getLogger(__name__)

# Never an id Overpass or Lantmäteriet hands out (the #602 lines use -602...).
_ID_BASE = 623_000


def _bridge_lines(roads: Optional[dict], to_m) -> list:
    from services.road_bridges import is_deck_bridge

    out = []
    for f in (roads or {}).get("features") or []:
        geom = f.get("geometry") or {}
        if geom.get("type") != "LineString" or not is_deck_bridge(f.get("properties") or {}):
            continue
        try:
            line = to_m(shape(geom))
        except Exception:  # noqa: BLE001 - a broken way is skipped
            continue
        if not line.is_empty and line.length > 0.0:
            out.append(line)
    return out


def _line_ends(lines: list, piece, other) -> Optional[tuple]:
    """The end, among the lines running through ``piece``, that lies
    nearest ``other``, as ``(point, line index)``; ``None`` when no line end
    lies within the gap plus ``BRIDGE_AREA_GAP_FACE_M`` of it."""
    from shapely.geometry import Point

    reach = piece.distance(other) + BRIDGE_AREA_GAP_FACE_M
    best = None
    for k, line in enumerate(lines):
        if not line.intersects(piece):
            continue
        for end in (line.coords[0], line.coords[-1]):
            d = other.distance(Point(end))
            if d <= reach and (best is None or d < best[0]):
                best = (d, end, k)
    return None if best is None else (best[1], best[2])


def gap_fill(a, b, bridge) -> Optional[object]:
    """The polygon that joins pieces ``a`` and ``b`` (metric) through the
    gap ``bridge`` crosses, or ``None`` when they are not two pieces split
    at that bridge."""
    gap = a.distance(b)
    if not (0.0 < gap <= BRIDGE_AREA_GAP_MAX_M):
        return None
    reach = gap + BRIDGE_AREA_GAP_FACE_M
    face_a = a.intersection(b.buffer(reach))
    face_b = b.intersection(a.buffer(reach))
    if face_a.is_empty or face_b.is_empty:
        return None
    fill = shapely.union_all([face_a, face_b]).convex_hull
    between = fill.difference(shapely.union_all([a, b]))
    if between.is_empty or not bridge.intersects(between):
        return None
    across = shapely.shortest_line(a, b)
    middle = across.interpolate(0.5, normalized=True)
    if bridge.distance(middle) > max(BRIDGE_AREA_GAP_REACH_M, gap / 2.0):
        return None
    return fill


def join_area_gaps_under_bridges(
    water: Optional[dict], roads: Optional[dict], bbox: tuple[float, float, float, float],
) -> dict:
    """Append to ``water`` (a FeatureCollection, changed in place) one river
    line per gap closed under a bridge (see the module). Call it after the
    #602 centre lines are drawn: it joins the ends of the lines through the
    two pieces. ``roads``: the map's road ways, WGS84 GeoJSON; ``bbox``:
    (west, south, east, north) in degrees. Returns the stats: ``joined``
    (gaps closed) and ``max_gap_m``."""
    from shapely.geometry import LineString

    from services.river_area_centrelines import (
        FLOWING_AREA_TYPES, _is_wet_line, _local_projection, _merged_areas,
    )

    stats = {"joined": 0, "max_gap_m": 0.0}
    features = (water or {}).get("features") or []
    area_feats = [
        f for f in features
        if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
        and (f.get("properties") or {}).get("water_type") in FLOWING_AREA_TYPES
    ]
    if len(area_feats) < 2:
        return stats
    to_m, to_deg = _local_projection(bbox)
    bridges = _bridge_lines(roads, to_m)
    if not bridges:
        return stats
    pieces = _merged_areas(area_feats, bbox, to_m)
    if len(pieces) < 2:
        return stats
    line_feats, lines = [], []
    for f in features:
        if not _is_wet_line(f) or (f.get("geometry") or {}).get("type") != "LineString":
            continue
        try:
            lines.append(to_m(shape(f["geometry"])))
            line_feats.append(f)
        except Exception:  # noqa: BLE001
            continue
    if not lines:
        return stats
    tree = shapely.STRtree(pieces)

    added = []
    done = set()
    for bridge in bridges:
        near = sorted(int(i) for i in tree.query(bridge, predicate="dwithin",
                                                 distance=BRIDGE_AREA_GAP_MAX_M))
        for n, i in enumerate(near):
            for j in near[n + 1:]:
                if (i, j) in done or gap_fill(pieces[i], pieces[j], bridge) is None:
                    continue
                end_i = _line_ends(lines, pieces[i], pieces[j])
                end_j = _line_ends(lines, pieces[j], pieces[i])
                if end_i is None or end_j is None or end_i[1] == end_j[1]:
                    continue
                link = LineString([end_i[0], end_j[0]])
                if not link.intersects(bridge):
                    continue
                done.add((i, j))
                props = dict(line_feats[end_i[1]].get("properties") or {})
                added.append({
                    "type": "Feature",
                    "geometry": mapping(to_deg(link)),
                    "properties": {
                        "osm_id": -(_ID_BASE + len(added) + 1),
                        "water_type": props.get("water_type") or "river",
                        "name": props.get("name") or "",
                        "natural": "",
                        "waterway": props.get("water_type") or "river",
                        "intermittent": "no",
                        "bridge_gap_link": True,
                    },
                })
                stats["joined"] += 1
                stats["max_gap_m"] = max(stats["max_gap_m"], round(pieces[i].distance(pieces[j]), 1))
    if added:
        water["features"] = features + added
        logger.info(
            f"River areas: {stats['joined']} gap(s) under a bridge joined by a line "
            f"(up to {stats['max_gap_m']:g} m, #623)"
        )
    return stats
