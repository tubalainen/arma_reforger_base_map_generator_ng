"""
GeoJSON element processing helpers.

Common patterns for converting Overpass API elements to GeoJSON features:
coordinate extraction, ring closing, multipolygon relation assembly (outer
ways joined into rings, inner rings as holes) and geometry construction.
"""

from __future__ import annotations


def extract_coords_from_geometry(geometry_points: list[dict]) -> list[list[float]]:
    """
    Extract [lng, lat] coordinate pairs from Overpass geometry points.

    Args:
        geometry_points: List of {"lon": float, "lat": float} dicts from Overpass API

    Returns:
        List of [lng, lat] coordinate pairs
    """
    return [[pt["lon"], pt["lat"]] for pt in geometry_points]


def close_ring(coords: list[list[float]]) -> list[list[float]]:
    """
    Ensure a coordinate ring is closed (first point == last point).

    If the ring is already closed, returns it unchanged.
    If not, appends a copy of the first point.
    """
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def _join_ways_into_rings(
    ways: list[list[list[float]]],
) -> tuple[list[list[list[float]]], int]:
    """Join OSM member ways end to end into closed rings.

    A multipolygon's outline is drawn as several ways that share their end
    nodes; a way that closes on itself is a ring already. Ways are joined
    where an end point of one equals an end point of another (OSM node
    coordinates are identical where the node is shared), reversing a way when
    it is drawn the other way round.

    Returns:
        (closed rings, number of chains that did not close). A chain that
        does not close is left out: closing it with a straight chord would
        draw a sliver that is not in the data (#318).
    """
    pool = [[list(p) for p in w] for w in ways if len(w) >= 2]
    rings: list[list[list[float]]] = []
    open_chains = 0
    while pool:
        chain = pool.pop(0)
        while chain[0] != chain[-1]:
            for i, way in enumerate(pool):
                if way[0] == chain[-1]:
                    chain = chain + way[1:]
                elif way[-1] == chain[-1]:
                    chain = chain + way[-2::-1]
                elif way[-1] == chain[0]:
                    chain = way + chain[1:]
                elif way[0] == chain[0]:
                    chain = way[::-1] + chain[1:]
                else:
                    continue
                pool.pop(i)
                break
            else:
                break  # nothing more joins on: this chain stays open
        if chain[0] == chain[-1] and len(chain) >= 4:
            rings.append(chain)
        else:
            open_chains += 1
    return rings, open_chains


def _member_ways(element: dict, roles: tuple[str, ...]) -> list[list[list[float]]]:
    return [
        extract_coords_from_geometry(member["geometry"])
        for member in element.get("members", [])
        if member.get("type", "way") == "way"
        and member.get("role", "") in roles
        and member.get("geometry")
        and all(pt is not None for pt in member["geometry"])
    ]


def _ring_coords(ring) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in ring.coords]


def polygons_from_relation(element: dict) -> tuple[list[list[list[list[float]]]], int]:
    """Assemble an OSM multipolygon relation into polygons with holes.

    Outer member ways (role ``outer``, or an empty role, which OSM tools read
    as outer) are joined end to end into rings; inner member ways the same.
    Each inner ring becomes a hole of the smallest outer ring that contains
    it, so an island in a lake, or a pond on that island, comes out right.

    Returns:
        (polygons, open chains dropped). Each polygon is a list of rings in
        GeoJSON order: the exterior first, then its holes.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    outer_rings, open_outer = _join_ways_into_rings(_member_ways(element, ("outer", "")))
    inner_rings, open_inner = _join_ways_into_rings(_member_ways(element, ("inner",)))

    outers = []
    for ring in outer_rings:
        try:
            poly = Polygon(ring)
            if not poly.is_valid:  # a ring that crosses itself: test against its area
                poly = poly.buffer(0)
        except Exception:
            continue
        if poly.area > 0:
            outers.append((poly, ring))
    outers.sort(key=lambda item: item[0].area)

    holes: list[list[list[list[float]]]] = [[] for _ in outers]
    for ring in inner_rings:
        # The smallest outer that holds the whole inner ring: a point test
        # would hand an island to the pond in its middle.
        try:
            inner = Polygon(ring)
            if not inner.is_valid:
                inner = inner.buffer(0)
            probe = inner.representative_point()
        except Exception:
            continue
        owner = next((i for i, (poly, _) in enumerate(outers) if poly.covers(inner)), None)
        if owner is None:  # touching or slightly crossing the outline
            owner = next((i for i, (poly, _) in enumerate(outers) if poly.contains(probe)), None)
        if owner is not None:
            holes[owner].append(ring)

    polygons: list[list[list[list[float]]]] = []
    for (poly, ring), own_holes in zip(outers, holes):
        candidate = Polygon(ring, own_holes)
        if candidate.is_valid:
            polygons.append([ring, *own_holes])
            continue
        # Inner members that share an edge, or touch the outline along a
        # stretch, make an invalid polygon. Cut the holes out as areas instead.
        try:
            cut = poly.difference(unary_union([Polygon(h).buffer(0) for h in own_holes])) if own_holes else poly
        except Exception:
            polygons.append([ring])
            continue
        parts = [cut] if cut.geom_type == "Polygon" else [
            g for g in getattr(cut, "geoms", []) if g.geom_type == "Polygon"
        ]
        for part in parts:
            if part.is_empty:
                continue
            polygons.append([_ring_coords(part.exterior)] + [_ring_coords(r) for r in part.interiors])
    return polygons, open_outer + open_inner


def make_polygon_or_multi(polygons: list[list[list[list[float]]]]) -> dict:
    """
    Construct a GeoJSON Polygon or MultiPolygon geometry.

    Args:
        polygons: List of polygons, each a list of rings (exterior first,
            then holes)

    Returns:
        GeoJSON geometry dict with type "Polygon" or "MultiPolygon"
    """
    if len(polygons) == 1:
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}
