"""
Railways, step 1 of #355: the ground a track lies on, base game only.

OSM ``railway`` ways (``osm_service``, category ``railways``) become:

* a bed in the heightmap: level across, smoothed hard along the line, with
  1:1.5 embankments and cuttings back to the natural ground. The bed is laid
  by ``road_bed.build_road_bed`` as one more class of piece, above every road,
  so that a road crossing the line on the level meets it at one height (the
  junction join every road junction already gets);
* a strip of ballast on top, painted into the gravel mask;
* ground kept clear of trees, scrub and hedges, and of buildings that OSM put
  on the track.

Bridges and tunnels get none of that: the bed would be a dam across the
valley or a trench through the hill. A map without rail is left exactly as it
was: the pipeline drops the ``railways`` category when nothing of it lies on
the terrain, and nothing below runs.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

from config.railways import (
    RAIL_BALLAST_MASK,
    RAIL_BED_WIDTH_M,
    RAIL_BED_WIDTH_NARROW_M,
    RAIL_BED_WIDTH_PROP,
    RAIL_BRIDGE_PROP,
    RAIL_BUILDING_MARGIN_M,
    RAIL_CLEARANCE_LINE_M,
    RAIL_CLEARANCE_YARD_M,
    RAIL_KIND_BED,
    RAIL_KIND_LINE,
    RAIL_KIND_YARD,
    RAILWAY_VALUES,
    RAIL_TUNNEL_PROP,
)

logger = logging.getLogger(__name__)

# Gauges narrower than standard, in millimetres, get the narrow bed.
_STANDARD_GAUGE_MM = 1435


def rail_kind(tags: dict) -> Optional[str]:
    """What an OSM way tagged ``railway=*`` becomes: ``line``, ``yard`` or
    ``bed`` (``config.railways``), or ``None`` for anything else."""
    value = (tags or {}).get("railway", "")
    if value not in RAILWAY_VALUES:
        return None
    if value == "abandoned":
        return RAIL_KIND_BED
    if (tags or {}).get("service"):
        return RAIL_KIND_YARD
    return RAIL_KIND_LINE


def is_structure(props: dict) -> bool:
    """A way on a bridge or in a tunnel: not on the ground."""
    for key in ("bridge", "tunnel"):
        value = (props or {}).get(key)
        if value not in (None, "", "no", False):
            return True
    return False


def _narrow(props: dict) -> bool:
    if props.get("railway") == "narrow_gauge":
        return True
    gauge = str(props.get("gauge") or "").split(";")[0].strip()
    try:
        return 0 < int(gauge) < _STANDARD_GAUGE_MM
    except ValueError:
        return False


def bed_width_m(props: dict) -> float:
    """Top width of the bed under one way."""
    return RAIL_BED_WIDTH_NARROW_M if _narrow(props) else RAIL_BED_WIDTH_M


def clearance_m(props: dict) -> float:
    """How far trees keep from the centre line; 0 for an old bed."""
    kind = props.get("rail_kind")
    if kind == RAIL_KIND_LINE:
        return RAIL_CLEARANCE_LINE_M
    if kind == RAIL_KIND_YARD:
        return RAIL_CLEARANCE_YARD_M
    return 0.0


def _features(collection: Optional[dict]) -> list:
    return list((collection or {}).get("features") or [])


def _local_line(feature: dict, transformer):
    """``feature`` (WGS84) as a shapely line in terrain metres, or ``None``."""
    import numpy as np
    from shapely.geometry import LineString

    geom = feature.get("geometry") or {}
    coords = geom.get("coordinates") or []
    if geom.get("type") != "LineString" or len(coords) < 2:
        return None
    arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
    x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
    line = LineString(list(zip(x.tolist(), z.tolist())))
    return line if line.length > 0 else None


def _terrain_box(transformer):
    from shapely.geometry import box

    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return None
    return box(0.0, 0.0, float(size[0]), float(size[1]))


def on_terrain(railways: Optional[dict], transformer) -> dict:
    """The ways of ``railways`` with some part on the terrain rectangle (the
    Overpass box is the area the user drew, which the terrain only
    approximates). Without a transformer every way is kept."""
    features = _features(railways)
    terrain = _terrain_box(transformer) if transformer is not None else None
    if terrain is None:
        return {"type": "FeatureCollection", "features": features}
    kept = []
    for feature in features:
        line = _local_line(feature, transformer)
        if line is not None and line.intersects(terrain):
            kept.append(feature)
    return {"type": "FeatureCollection", "features": kept}


def ground_ways(railways: Optional[dict]) -> list:
    """The ways that run on the ground: no bridge, no tunnel."""
    return [f for f in _features(railways) if not is_structure(f.get("properties") or {})]


def bed_features(railways: Optional[dict], track: bool = False) -> dict:
    """The ways that get a bed, chained end to end.

    OSM cuts a line into ways every few hundred metres (at a bridge, a
    station, a change of speed). The bed's height is smoothed along a piece
    over ``RAIL_BED_PROFILE_SIGMA_M`` and its ends are held to the ground
    they stand on, so a line left in its ways would be held to the ground
    every few hundred metres. Ways of one kind and width are joined wherever
    exactly two meet; a switch, a bridge or a tunnel ends a piece, and
    pieces that meet are given one height there (``road_bed``'s junctions).

    Each feature carries ``rail_kind`` and ``RAIL_BED_WIDTH_PROP``, and one
    that ends at a bridge the bridge's other end (``RAIL_BRIDGE_PROP``, #733),
    at a tunnel which of its ends does (``RAIL_TUNNEL_PROP``, #804).

    With ``track`` (#355 step 2), a way that gets Rail Enfusion Redux track
    (``rail_track.is_track_way``) has a bed as wide as the pieces
    (``RAIL_TRACK_BED_WIDTH_M``): their embankment skirt then sits on the
    level top, with room for the chain's distance from the OSM line.
    """
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge

    from services.rail_bed import bridge_ends, tunnel_ends

    bridges, mouths = bridge_ends(railways), tunnel_ends(railways)
    groups: dict[tuple[str, float], list] = {}
    for feature in ground_ways(railways):
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        width = bed_width_m(props)
        if track:
            from config.rail_track import RAIL_TRACK_BED_WIDTH_M
            from services.rail_track import is_track_way

            if is_track_way(props):
                width = max(width, RAIL_TRACK_BED_WIDTH_M)
        key = (props.get("rail_kind") or RAIL_KIND_LINE, width)
        groups.setdefault(key, []).append(
            LineString([(float(c[0]), float(c[1])) for c in coords])
        )
    out = []
    for (kind, width), lines in sorted(groups.items()):
        merged = linemerge(MultiLineString(lines)) if len(lines) > 1 else lines[0]
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        for part in parts:
            coords = [[x, y] for x, y in part.coords]
            if len(coords) < 2:
                continue
            props = {"rail_kind": kind, RAIL_BED_WIDTH_PROP: width}
            over = {name: bridges[_key(c)] for name, c in (("start", coords[0]), ("end", coords[-1]))
                    if _key(c) in bridges}
            if over:
                props[RAIL_BRIDGE_PROP] = over
            at_tunnel = [name for name, c in (("start", coords[0]), ("end", coords[-1])) if _key(c) in mouths]
            if at_tunnel:
                props[RAIL_TUNNEL_PROP] = at_tunnel
            out.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": props,
            })
    return {"type": "FeatureCollection", "features": out}


def ballast_features(railways: Optional[dict]) -> dict:
    """The ways painted with ballast: on the ground, and not an old bed."""
    return {
        "type": "FeatureCollection",
        "features": [
            f for f in ground_ways(railways)
            if (f.get("properties") or {}).get("rail_kind") != RAIL_KIND_BED
        ],
    }


def _key(coord) -> tuple[float, float]:
    return (round(float(coord[0]), 7), round(float(coord[1]), 7))


def crossing_points(railways: Optional[dict], roads: Optional[dict]) -> list:
    """The level crossings: points a railway on the ground shares with a road
    on the ground (the node OSM tags ``railway=level_crossing``). A road over
    or under the line shares no point with it. ``[lon, lat]`` each."""
    rail = set()
    for feature in ground_ways(railways):
        for coord in (feature.get("geometry") or {}).get("coordinates") or []:
            rail.add(_key(coord))
    if not rail:
        return []
    found = set()
    for feature in _features(roads):
        props = feature.get("properties") or {}
        if is_structure(props):
            continue
        for coord in (feature.get("geometry") or {}).get("coordinates") or []:
            key = _key(coord)
            if key in rail:
                found.add(key)
    return [list(point) for point in sorted(found)]


def bed_tops(railways: Optional[dict], transformer, track: bool = False):
    """The top of every running or yard track's bed and its margin, in
    terrain metres, or None without one. With ``track`` (#355 step 2) a main
    line's bed is the wider one its track pieces stand on
    (``bed_features``)."""
    from shapely.ops import unary_union

    tops = []
    for feature in ground_ways(railways):
        props = feature.get("properties") or {}
        if props.get("rail_kind") == RAIL_KIND_BED:
            continue
        line = _local_line(feature, transformer)
        if line is not None:
            width = bed_width_m(props)
            if track:
                from config.rail_track import RAIL_TRACK_BED_WIDTH_M
                from services.rail_track import is_track_way

                if is_track_way(props):
                    width = max(width, RAIL_TRACK_BED_WIDTH_M)
            tops.append(line.buffer(width / 2.0 + RAIL_BUILDING_MARGIN_M))
    return unary_union(tops) if tops else None


def drop_buildings_on_bed(
    buildings: Optional[list], railways: Optional[dict], transformer,
    track: bool = False,
) -> dict:
    """Remove from ``buildings`` (in place) every building whose prefab box
    reaches onto the top of the bed of a running or yard track. Returns the
    counts.

    Only the top of the bed: a station building beside the track stays. An
    old bed (``abandoned``) keeps what has been built on it since.
    ``track``: see ``bed_tops``.
    """
    stats = {"considered": len(buildings or ()), "dropped": 0, "dropped_by_type": {}}
    if not buildings or transformer is None:
        return stats
    from shapely.geometry import Point, Polygon

    from services.building_pads import place_building

    bed = bed_tops(railways, transformer, track)
    if bed is None:
        return stats
    dropped = []
    by_type: Counter = Counter()
    for index, building in enumerate(buildings):
        placed = place_building(building, transformer)
        if placed is None:
            continue
        corners = placed.corners()
        shape = Polygon(corners) if corners else Point(placed.centre_x, placed.centre_z)
        if shape.intersects(bed):
            dropped.append(index)
            by_type[str(building.get("building_type") or "yes")] += 1
    if dropped:
        gone = set(dropped)
        buildings[:] = [b for k, b in enumerate(buildings) if k not in gone]
        stats["dropped"] = len(dropped)
        stats["dropped_by_type"] = dict(by_type.most_common())
    return stats


def keep_clear_lines(railways: Optional[dict], transformer) -> list:
    """Where the trees keep off: ``(line, reach_m)`` in terrain metres, one
    per way on the ground that has a clearance."""
    out = []
    for feature in ground_ways(railways):
        props = feature.get("properties") or {}
        reach = clearance_m(props)
        if reach <= 0:
            continue
        line = _local_line(feature, transformer)
        if line is not None:
            out.append((line, reach))
    return out


def summary(
    railways: Optional[dict],
    transformer=None,
    crossings: Optional[list] = None,
    bed: Optional[dict] = None,
    buildings_dropped: int = 0,
) -> dict:
    """The ``railways`` block of the metadata and the import manifest."""
    from config.enfusion import SURFACE_MATERIAL_MAP

    features = _features(railways)
    terrain = _terrain_box(transformer) if transformer is not None else None
    by_value: dict[str, dict] = {}
    by_kind: dict[str, dict] = {}
    bridges = tunnels = 0
    for feature in features:
        props = feature.get("properties") or {}
        length = 0.0
        if transformer is not None:
            line = _local_line(feature, transformer)
            if line is not None:
                length = (line.intersection(terrain) if terrain is not None else line).length
        for table, key in ((by_value, props.get("railway") or "?"),
                           (by_kind, props.get("rail_kind") or "?")):
            entry = table.setdefault(key, {"ways": 0, "km": 0.0})
            entry["ways"] += 1
            entry["km"] += length / 1000.0
        if str(props.get("bridge", "no")) not in ("", "no"):
            bridges += 1
        elif str(props.get("tunnel", "no")) not in ("", "no"):
            tunnels += 1
    for table in (by_value, by_kind):
        for entry in table.values():
            entry["km"] = round(entry["km"], 2)
    return {
        "detected": True,
        # Step 1 of #355: the bed and its ballast, no rails.
        "option": "bed_only",
        "ways": len(features),
        "km": round(sum(e["km"] for e in by_value.values()), 2),
        "by_value": dict(sorted(by_value.items())),
        "by_kind": dict(sorted(by_kind.items())),
        # Left to the user: no bed is laid on them, and nothing is built.
        "bridges": bridges,
        "tunnels": tunnels,
        "level_crossings": len(crossings or ()),
        "ballast_mask": RAIL_BALLAST_MASK,
        "ballast_material": SURFACE_MATERIAL_MAP.get(RAIL_BALLAST_MASK),
        "buildings_dropped": int(buildings_dropped),
        "bed": bed,
    }
