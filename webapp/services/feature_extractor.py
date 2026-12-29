"""
Feature extraction service.

Extracts and processes geographic features for Arma Reforger:
- Water bodies (lakes, rivers, coastline)
- Forests (areas, type, density)
- Buildings (footprints, type, height)
- Land use classification
"""

import logging
from collections.abc import Sequence
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def extract_water_features(water_data: dict, country_code: str = "UNKNOWN", job = None) -> dict:
    """
    Process water features for Enfusion export.

    Classifies water bodies and generates placement data:
    - Lakes -> flat water surface entities
    - Rivers -> water flow splines
    - Coastline -> ocean entity boundaries
    - Wetlands -> special surface areas

    Args:
        water_data: GeoJSON FeatureCollection of water features
        country_code: For country-specific rules

    Returns:
        Processed water feature data
    """
    if not water_data or not water_data.get("features"):
        return {
            "lakes": [], "rivers": [], "coastlines": [], "wetlands": [],
            # Zero-filled, not empty: `stats` carries the same keys whether or
            # not the drawn area has water, the way road_processor already
            # does. An empty dict made `stats["lakes"]` a KeyError on any
            # water-free map and left callers reaching for .get(..., 0).
            "stats": {"lakes": 0, "rivers": 0, "coastlines": 0, "wetlands": 0},
        }

    lakes = []
    rivers = []
    coastlines = []
    wetlands = []

    for feature in water_data["features"]:
        props = feature.get("properties", {})
        geom = feature.get("geometry", {})
        water_type = props.get("water_type", "")
        geom_type = geom.get("type", "")

        if water_type in ("lake", "pond", "reservoir", "water", "basin"):
            if geom_type in ("Polygon", "MultiPolygon"):
                lakes.append({
                    "name": props.get("name", f"Lake_{props.get('osm_id', 'unknown')}"),
                    "osm_id": props.get("osm_id"),
                    "type": water_type,
                    "geometry": geom,
                    "area_estimate": _estimate_polygon_area(geom),
                })

        elif water_type in ("river", "stream", "canal"):
            if geom_type == "LineString":
                rivers.append({
                    "name": props.get("name", f"River_{props.get('osm_id', 'unknown')}"),
                    "osm_id": props.get("osm_id"),
                    "type": water_type,
                    "width_estimate": _estimate_river_width(water_type),
                    "geometry": geom,
                    "intermittent": props.get("intermittent", "no") == "yes",
                })

        elif water_type == "coastline":
            coastlines.append({
                "osm_id": props.get("osm_id"),
                "geometry": geom,
            })

        elif water_type == "wetland":
            wetlands.append({
                "name": props.get("name", ""),
                "osm_id": props.get("osm_id"),
                "geometry": geom,
            })

    stats = {
        "lakes": len(lakes),
        "rivers": len(rivers),
        "coastlines": len(coastlines),
        "wetlands": len(wetlands),
    }

    # Calculate total area of lakes
    total_lake_area = sum(lake.get("area_estimate", 0) for lake in lakes)

    logger.info(
        f"Extracted water features: {stats['lakes']} lakes ({total_lake_area:.1f} km²), "
        f"{stats['rivers']} rivers/streams, {stats['coastlines']} coastline segments, "
        f"{stats['wetlands']} wetlands"
    )

    if job:
        job.add_log(
            f"✓ Water extraction: {stats['lakes']} lakes ({total_lake_area:.1f} km²), "
            f"{stats['rivers']} rivers, {stats['coastlines']} coastline segments, "
            f"{stats['wetlands']} wetlands",
            "success"
        )

    return {
        "lakes": lakes,
        "rivers": rivers,
        "coastlines": coastlines,
        "wetlands": wetlands,
        "stats": stats,
    }


def _estimate_river_width(water_type: str) -> float:
    """Estimate river width based on type."""
    widths = {
        "river": 15.0,
        "stream": 3.0,
        "canal": 8.0,
        "ditch": 1.5,
        "drain": 2.0,
    }
    return widths.get(water_type, 5.0)


def _estimate_polygon_area(geom: dict) -> float:
    """
    Rough area estimate in km^2 from GeoJSON polygon (WGS84 degrees).

    Uses the polygon centroid latitude for the longitude scale factor.
    At latitude phi: 1 deg lon ≈ 111.320 * cos(phi) km, 1 deg lat ≈ 110.540 km.
    """
    try:
        import math
        from shapely.geometry import shape
        poly = shape(geom)
        center_lat = poly.centroid.y
        km_per_deg_lon = 111.320 * math.cos(math.radians(center_lat))
        km_per_deg_lat = 110.540
        # poly.area is in degree^2, convert to km^2
        return poly.area * km_per_deg_lon * km_per_deg_lat
    except Exception:
        return 0


def extract_forest_features(
    forest_data: dict,
    country_code: str = "UNKNOWN",
    job = None,
) -> dict:
    """
    Process forest areas for Enfusion vegetation placement.

    Classifies forest type and estimates density:
    - Coniferous (pine, spruce) -> Nordic boreal forests
    - Deciduous (birch, beech, oak) -> Southern areas
    - Mixed -> Transition zones

    Args:
        forest_data: GeoJSON FeatureCollection of forests
        country_code: For biome-specific rules

    Returns:
        Processed forest data with type and density info
    """
    if not forest_data or not forest_data.get("features"):
        return {"forests": [], "stats": {"total_areas": 0, "by_type": {}}}

    forests = []

    # Country-specific default forest type
    default_forest_type = {
        "NO": "coniferous",
        "SE": "coniferous",
        "FI": "coniferous",
        "DK": "deciduous",
        "EE": "mixed",
        "LV": "mixed",
        "LT": "mixed",
    }.get(country_code, "mixed")

    for feature in forest_data["features"]:
        props = feature.get("properties", {})
        geom = feature.get("geometry", {})
        geom_type = geom.get("type", "")

        if geom_type not in ("Polygon", "MultiPolygon"):
            continue

        # Determine forest type
        leaf_type = props.get("leaf_type", "")
        area_type = props.get("type", "")

        if leaf_type == "needleleaved":
            forest_type = "coniferous"
        elif leaf_type == "broadleaved":
            forest_type = "deciduous"
        elif leaf_type == "mixed":
            forest_type = "mixed"
        elif area_type == "scrub":
            forest_type = "scrub"
        elif area_type == "heath":
            forest_type = "heath"
        else:
            forest_type = default_forest_type

        # Estimate tree density (0-1 scale)
        if forest_type in ("scrub", "heath"):
            density = 0.3
        elif forest_type == "coniferous":
            density = 0.7
        elif forest_type == "deciduous":
            density = 0.6
        else:
            density = 0.65

        # Enfusion vegetation species mapping
        species = _get_species_for_type(forest_type, country_code)

        forests.append({
            "name": props.get("name", ""),
            "osm_id": props.get("osm_id"),
            "forest_type": forest_type,
            "density": density,
            "species": species,
            "geometry": geom,
            "area_km2": _estimate_polygon_area(geom),
        })

    stats = {
        "total_areas": len(forests),
        "by_type": {},
    }
    for f in forests:
        t = f["forest_type"]
        stats["by_type"][t] = stats["by_type"].get(t, 0) + 1

    # Calculate total forest area
    total_forest_area = sum(f.get("area_km2", 0) for f in forests)

    logger.info(
        f"Extracted {stats['total_areas']} forest areas ({total_forest_area:.1f} km²). "
        f"By type: {stats['by_type']}"
    )

    if job:
        type_details = ", ".join([f"{k}: {v}" for k, v in stats['by_type'].items()])
        job.add_log(
            f"✓ Forest extraction: {stats['total_areas']} areas ({total_forest_area:.1f} km²) "
            f"by type ({type_details})",
            "success"
        )

    return {
        "forests": forests,
        "stats": stats,
    }


def _get_species_for_type(forest_type: str, country_code: str) -> list:
    """Get tree species list for a given forest type and country."""
    species_map = {
        ("coniferous", "NO"): ["spruce", "pine", "juniper"],
        ("coniferous", "SE"): ["spruce", "pine"],
        ("coniferous", "FI"): ["spruce", "pine", "birch"],
        ("deciduous", "NO"): ["birch", "oak", "elm"],
        ("deciduous", "SE"): ["birch", "beech", "oak"],
        ("deciduous", "FI"): ["birch", "aspen"],
        ("deciduous", "DK"): ["beech", "oak", "ash"],
        ("mixed", "NO"): ["spruce", "pine", "birch"],
        ("mixed", "SE"): ["spruce", "pine", "birch", "oak"],
        ("mixed", "FI"): ["spruce", "pine", "birch"],
        ("mixed", "EE"): ["pine", "spruce", "birch", "aspen"],
        ("mixed", "LV"): ["pine", "spruce", "birch"],
        ("mixed", "LT"): ["pine", "spruce", "oak", "birch"],
    }

    key = (forest_type, country_code)
    if key in species_map:
        return species_map[key]

    # Generic defaults
    defaults = {
        "coniferous": ["spruce", "pine"],
        "deciduous": ["birch", "oak", "beech"],
        "mixed": ["spruce", "pine", "birch"],
        "scrub": ["juniper", "willow"],
        "heath": ["heather"],
    }
    return defaults.get(forest_type, ["generic_tree"])


def _building_outlines(features: list):
    """``(properties, Polygon geometry)`` per building outline.

    A building drawn as a multipolygon relation (#388) can have several
    outer rings, each a building of its own on the ground (the wings of one
    institution, say): each becomes its own Polygon, with its holes. Other
    geometry types are not buildings and are skipped.
    """
    for feature in features:
        props = feature.get("properties", {}) or {}
        geom = feature.get("geometry", {}) or {}
        if geom.get("type") == "Polygon":
            yield props, geom
        elif geom.get("type") == "MultiPolygon":
            for rings in geom.get("coordinates") or []:
                if rings:
                    yield props, {"type": "Polygon", "coordinates": rings}


def _lm_building_summary(buildings: list, lm_stats: Optional[dict]) -> Optional[dict]:
    """What Lantmäteriet's register gave the map (#397): placed buildings per
    registered purpose and per prefab category, plus the fetch/merge counts.
    None when no building came from it."""
    placed = [b for b in buildings if b.get("source") == "lantmateriet"]
    if not placed and not lm_stats:
        return None
    by_purpose: dict = {}
    by_category: dict = {}
    for b in placed:
        purpose = b.get("lm_purpose") or "(none)"
        by_purpose[purpose] = by_purpose.get(purpose, 0) + 1
        cat = b.get("prefab_category") or "(none)"
        by_category[cat] = by_category.get(cat, 0) + 1
    out = dict(lm_stats or {})
    out.pop("by_type", None)
    out["placed"] = len(placed)
    out["placed_by_purpose"] = dict(sorted(by_purpose.items(), key=lambda kv: -kv[1]))
    out["placed_by_category"] = dict(sorted(by_category.items(), key=lambda kv: -kv[1]))
    return out


def extract_building_features(
    building_data: dict,
    country_code: str = "UNKNOWN",
    job = None,
    object_pack: str | Sequence[str] | None = None,
) -> dict:
    """
    Process building footprints for Enfusion object placement.

    Maps building types to Enfusion prefabs and generates
    placement coordinates.

    Args:
        building_data: GeoJSON FeatureCollection of buildings
        country_code: For country-specific building style rules
        object_pack: a ``config.object_packs`` key, or several in order
            (#766). Buildings then come from those packs' catalogue where
            it has one for the category (#309); ``None`` is the base game
            only.

    Returns:
        Processed building data with prefab mapping
    """
    if not building_data or not building_data.get("features"):
        return {"buildings": [], "stats": {"total": 0, "by_type": {}}}

    buildings = []
    skipped_open_roofs = 0
    skipped_types: dict[str, int] = {}
    # #588: shop houses given up because their gable cannot face the road.
    shop_house_fallbacks = {"no_road": 0, "long_side_to_road": 0}

    # Building type -> prefab category: config.buildings.BUILDING_TYPE_CATEGORY,
    # the one table every source of a building's use extends (#388).
    # Asked with the outline's size below: a pack has types of its own (#766).
    from config.building_types import BUILDING_SKIP_REASONS
    from config.buildings import building_type_category, pack_terrace_row

    # #574: terrace units that share a wall become one row first.
    from services.terrace_rows import ROW_KEY, merge_terrace_units
    outlines, terrace_rows = merge_terrace_units(_building_outlines(building_data["features"]))

    for props, geom in outlines:

        building_type = props.get("building_type", "yes")
        height = props.get("height", 0)
        if not height:
            height_defaults = {
                "apartments": 15,
                "commercial": 12,
                "industrial": 8,
                "warehouse": 6,
                "church": 20,
                "residential": 6,
                "house": 6,
                "garage": 3,
                "shed": 3,
                "barn": 6,
            }
            height = height_defaults.get(building_type, 6)

        # Calculate centroid for placement
        try:
            import math
            from shapely.geometry import shape
            poly = shape(geom)
            centroid = poly.centroid
            center = [centroid.x, centroid.y]
            # Convert degree^2 to m^2 using centroid latitude
            m_per_deg_lon = 111320.0 * math.cos(math.radians(centroid.y))
            m_per_deg_lat = 110540.0
            footprint_area = poly.area * m_per_deg_lon * m_per_deg_lat
            # Oriented bounding rectangle in metres (#214, #294). The prefab
            # sizes in config.buildings are bounding boxes, so a building is
            # matched box against box, not polygon area against box, and the
            # prefab is turned to lie along the box's long side. Scale to
            # metres first: a rectangle or an angle taken in raw degrees is
            # skewed by cos(latitude) -- at 59 N a degree of longitude is
            # half a degree of latitude.
            # Own try: a failure here must not reset the centre.
            try:
                from shapely import affinity
                poly_m = affinity.scale(
                    poly, xfact=m_per_deg_lon, yfact=m_per_deg_lat,
                    origin=(centroid.x, centroid.y),
                )
                footprint_bbox, box_long, box_short, bearing = _footprint_box(poly_m)
            except Exception:
                footprint_bbox, box_long, box_short, bearing = 0.0, 0.0, 0.0, 0.0
        except Exception:
            coords = geom.get("coordinates", [[]])[0]
            if coords:
                center = [
                    sum(c[0] for c in coords) / len(coords),
                    sum(c[1] for c in coords) / len(coords),
                ]
            else:
                continue
            footprint_area = 0
            footprint_bbox, box_long, box_short, bearing = 0.0, 0.0, 0.0, 0.0

        type_category = building_type_category(building_type, footprint_bbox, object_pack)
        if type_category is None:
            # #564: a roof on posts (building=roof, carport) is not a closed
            # building; no prefab is placed for it, unless a pack has one.
            # #880: nor for a greenhouse, a ruin, a grandstand and the like.
            if building_type in BUILDING_SKIP_REASONS:
                skipped_types[building_type] = skipped_types.get(building_type, 0) + 1
            else:
                skipped_open_roofs += 1
            continue

        merged_row = props.get(ROW_KEY)
        if merged_row and box_long:
            # #574: units merged into a row. The row runs across their party
            # walls, which on a short row can be its short side, so its
            # length, depth and direction are the merge's, not the box's.
            box_long = float(merged_row["along"])
            box_short = float(merged_row["depth"])
            bearing = float(merged_row["bearing"])

        # #578: a shop, pub, restaurant, hotel or kiosk at its model's size
        # takes that model, decided on the category its type gives, before
        # the size rules below send a small shop to the house ladder.
        shop = _shop_choice(props, type_category, building_type, footprint_bbox,
                            (box_long, box_short), object_pack)
        gate = _shop_house_gate(props, shop, bearing if box_long else None)
        if gate:
            # #588: its front would face a neighbour or the yard; the rules
            # below give it what it had before #578.
            shop_house_fallbacks[gate] += 1
            shop = None
        from config.buildings import small_public_fallback
        prefab_category = small_public_fallback(type_category, footprint_bbox)
        if props.get("source") == "lantmateriet":
            # #397: a Swedish business or industrial building far from its
            # one prefab's size takes the generic ladder or the large stock.
            from config.buildings import lm_size_fallback
            prefab_category = lm_size_fallback(prefab_category, footprint_bbox, object_pack)
        else:
            # #880: an OSM works or warehouse far from the office's size.
            from config.buildings import not_a_farm_category, works_size_fallback
            prefab_category = works_size_fallback(prefab_category, footprint_bbox, object_pack)
            prefab_category = not_a_farm_category(
                prefab_category, building_type, footprint_bbox, object_pack)
        # #564 (owner, 2026-12-16): a large shop is a closed hall, from any source.
        from config.buildings import large_shop_fallback
        prefab_category = large_shop_fallback(prefab_category, building_type, footprint_bbox)
        if shop:
            prefab_category = shop[0]

        if (not shop and props.get("in_aerodrome")
                and prefab_category in ("Building_Generic", "Building_Outbuilding")):
            # #424: a building on an aerodrome big enough for the large
            # stock (a cowshed, the factory hall) is a hangar there.
            from config.buildings import building_catalogue, select_building_prefab as _pick
            large = building_catalogue(object_pack)[2].get(prefab_category, ())
            if _pick(prefab_category, footprint_bbox, (box_long, box_short),
                     pack=object_pack) in large:
                prefab_category = "Building_Hangar"

        # Look up the verified Enfusion prefab path, by category and size
        # (#214): within a category that has a size class, the prefab whose
        # measured footprint is closest; otherwise the category's one
        # prefab. An unknown size (0 above) keeps the category default.
        # None when the catalog has no entry for this category — the
        # buildings-layer emitter then skips the building rather than
        # fabricating a path that fails to resolve in Workbench.
        from config.buildings import building_yaw_deg, select_building_prefab
        validated_prefab = shop[1] if shop else select_building_prefab(
            prefab_category, footprint_bbox, (box_long, box_short),
            pack=object_pack, variant_key=props.get("osm_id"),
        )
        # The yaw that lays this prefab's own long axis along the
        # footprint's long side (#294): prefabs differ, some are long along
        # their local X and some along Z.
        rotation = building_yaw_deg(validated_prefab, bearing) if box_long else 0.0

        entry = {
            "osm_id": props.get("osm_id"),
            "osm_type": props.get("osm_type", "way"),
            # #397: the Lantmäteriet register's purpose, when that is the source.
            "source": props.get("source", "osm"),
            "lm_purpose": props.get("lm_purpose"),
            "name": props.get("name", ""),
            "building_type": building_type,
            "height_m": height,
            "center": center,
            "rotation_deg": rotation,
            "footprint_area_m2": footprint_area,
            "footprint_bbox_m2": footprint_bbox,
            "footprint_box_m": [box_long, box_short],
            "footprint_bearing_deg": bearing,
            "prefab_category": prefab_category,
            "enfusion_prefab": validated_prefab,
            "geometry": geom,
        }
        if shop:
            # #578: what made it a shop, for the counts and the tests.
            entry["shop_group"] = props.get("shop_group") or _own_shop_group(props)
            if props.get("shop_from_node"):
                entry["shop_from_node"] = True
        if props.get("door_bearing_deg") is not None:
            # #452: where a hangar's doors should face (services.aeroways).
            entry["door_bearing_deg"] = props["door_bearing_deg"]
        from config.buildings import KNOWN_BUILDING_PREFABS, terrace_row_units
        hangar = KNOWN_BUILDING_PREFABS["Building_Hangar"]
        row_units = terrace_row_units(building_type, box_long)
        if merged_row and box_long:
            row_units = int(merged_row["units"])
            entry["terrace_units_merged"] = int(merged_row["merged"])
        # #766: a pack's terrace, several homes in one prefab, before the
        # base game's row houses.
        pack_row = pack_terrace_row(building_type, box_long, object_pack)
        if prefab_category == "Building_Hangar" and box_long and validated_prefab == hangar:
            # #424: a big hangar is a row of Hangar_01 (the owner's choice).
            buildings.extend(_hangar_row_entries(entry, hangar))
        elif pack_row:
            prefab, n, pitch = pack_row
            buildings.extend(_terrace_row_entries(entry, n, prefab, pitch))
        elif row_units:
            # #564: a terrace longer than two houses is a row of houses.
            buildings.extend(_terrace_row_entries(entry, row_units))
        else:
            if validated_prefab and box_long:
                # #564: a church's tower to the west (or wherever the
                # catalogue says), on the same footprint.
                from config.buildings import church_tower_yaw
                entry["rotation_deg"] = church_tower_yaw(validated_prefab, rotation)
            buildings.append(entry)

    stats = {
        "total": len(buildings),
        "by_type": {},
    }
    if terrace_rows:
        # #574: only present when units were merged into a row.
        stats["terrace_rows"] = terrace_rows
    if skipped_open_roofs:
        # #564: only present when a roof or carport was skipped, so a map
        # without one has exactly the stats it had.
        stats["skipped_open_roofs"] = skipped_open_roofs
    if skipped_types:
        # #880: only present when there is one, as above.
        stats["skipped_types"] = skipped_types
        logger.info(
            "Buildings not placed, no prefab stands for them (#880): "
            + ", ".join(f"{k} {n}" for k, n in sorted(skipped_types.items(), key=lambda t: -t[1])))
    if any(shop_house_fallbacks.values()):
        # #588: only present when a shop house was given up.
        stats["shop_house_fallbacks"] = shop_house_fallbacks
        logger.info(
            f"Shop houses (#588): {sum(shop_house_fallbacks.values())} outline(s) keep the "
            f"generic rule, their gable front cannot face the road "
            f"({shop_house_fallbacks['long_side_to_road']} long side to the road, "
            f"{shop_house_fallbacks['no_road']} no road within reach)"
        )
    for b in buildings:
        t = b["building_type"]
        stats["by_type"][t] = stats["by_type"].get(t, 0) + 1

    # Get top 5 building types
    top_types = dict(sorted(stats["by_type"].items(), key=lambda x: x[1], reverse=True)[:5])

    logger.info(
        f"Extracted {stats['total']} buildings. "
        f"Top types: {top_types}"
    )

    if job:
        type_details = ", ".join([f"{k}: {v}" for k, v in list(top_types.items())[:5]])
        job.add_log(
            f"✓ Building extraction: {stats['total']} structures ({type_details})",
            "success"
        )

    return {
        "buildings": buildings,
        "stats": stats,
    }


def _own_shop_group(props: dict):
    from services.shops import building_shop_group

    return building_shop_group(props)


def _shop_choice(props: dict, type_category: str, building_type: str,
                 footprint_bbox: float, sides, object_pack=None) -> Optional[tuple[str, str]]:
    """#578: ``(category, prefab)`` when the building is a shop, pub,
    restaurant, hotel or kiosk at its model's size (config.buildings
    .shop_choice), else None. Its group is the one services.shops gave it
    (its own tags, or a shop node inside it); without that step, its own
    tags. Never an airfield building or a terrace laid as a row."""
    from config.buildings import TERRACE_ROW_TYPES, shop_choice

    group = props["shop_group"] if "shop_group" in props else _own_shop_group(props)
    if not group or props.get("in_aerodrome") or building_type in TERRACE_ROW_TYPES:
        return None
    return shop_choice(group, type_category, footprint_bbox, sides,
                       variant_key=props.get("osm_id"),
                       from_node=bool(props.get("shop_from_node")), pack=object_pack)


def _shop_house_gate(props: dict, shop, box_bearing_deg) -> Optional[str]:
    """#588: why a shop house ``shop`` (``_shop_choice``'s result) is given
    up, or None to keep it, and None for every other choice. Its front is on
    the gable, so it stays only where the road the outline carries
    (``services.building_fronts.mark_shop_house_roads``) is off a short side
    (``config.buildings.shop_house_faces_road``). An outline without a road
    bearing, the pass not run included, has no road to face."""
    from config.buildings import shop_house_faces_road
    from services.building_fronts import SHOP_ROAD_BEARING_KEY

    if not shop or shop[0] != "Building_Shop":
        return None
    road = props.get(SHOP_ROAD_BEARING_KEY)
    if road is None or box_bearing_deg is None:
        return "no_road"
    if not shop_house_faces_road(shop[1], box_bearing_deg, road):
        return "long_side_to_road"
    return None


def _hangar_row_entries(entry: dict, hangar: str) -> list[dict]:
    """#424: a hangar box filled with a row of ``hangar`` side by side
    (config.buildings.hangar_row), one entry per hangar. Each has its own
    centre, a box of its share and the outline of that share, so the pad,
    the clear ground and the emitter see one hangar each."""
    import math

    from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, hangar_row

    box_long, box_short = entry["footprint_box_m"]
    n, x_along = hangar_row(box_long, box_short)
    bearing = float(entry["footprint_bearing_deg"])
    # The prefab's yaw: its X along the row (yaw = bearing - 90) or its Z.
    yaw = round((bearing - 90.0) % 180.0 if x_along else bearing % 180.0, 2) % 180.0
    # #452: the half turn that opens the doors towards the pavement; the row
    # and its spacing are the same either way.
    # A single hangar that fits about as well either way round may take the
    # quarter turn too.
    from config.buildings import HANGAR_FIT_TIE, hangar_door_yaw, hangar_row_fits
    fits = hangar_row_fits(box_long, box_short)
    tie = n == 1 and all(f[1] == 1 for f in fits) and abs(fits[0][0] - fits[1][0]) < HANGAR_FIT_TIE
    yaw = hangar_door_yaw(yaw, entry.get("door_bearing_deg"), quarter_turns=tie)
    if n == 1:
        return [{**entry, "rotation_deg": yaw}]
    lon0, lat0 = entry["center"]
    m_lon = 111320.0 * math.cos(math.radians(lat0))
    m_lat = 110540.0
    t = math.radians(bearing)
    ux, uz = math.sin(t), math.cos(t)          # along the row (east, north)
    vx, vz = uz, -ux                           # across it
    step = box_long / n
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[hangar]
    out = []
    for k in range(n):
        d = (k - (n - 1) / 2.0) * step
        cx, cz = ux * d, uz * d
        corners = []
        for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
            ex = cx + sa * step / 2 * ux + sc * box_short / 2 * vx
            nz = cz + sa * step / 2 * uz + sc * box_short / 2 * vz
            corners.append([lon0 + ex / m_lon, lat0 + nz / m_lat])
        out.append({
            **entry,
            "row_index": k,
            "row_count": n,
            "center": [lon0 + cx / m_lon, lat0 + cz / m_lat],
            "rotation_deg": yaw,
            "footprint_area_m2": entry["footprint_area_m2"] / n,
            "footprint_bbox_m2": step * box_short,
            "footprint_box_m": [max(step, box_short), min(step, box_short)],
            "geometry": {"type": "Polygon", "coordinates": [corners]},
        })
    return out


def _terrace_row_entries(entry: dict, n: int, prefab: str | None = None,
                         pitch_m: float | None = None) -> list[dict]:
    """#564: a terrace box filled with ``n`` houses wall to wall along its
    long side (config.buildings.terrace_row_units), one entry per house.
    Each house is one prefab width along the row (TERRACE_ROW_PITCH_M: its
    party walls meet its neighbours'), the row is centred on the box, and the houses alternate
    between the row's two colour variants (``terrace_row_prefab``). Each
    entry has its own centre, the outline of its share and a box of its
    share, so the pads, the yards and the overlap pass see one house each.
    With ``prefab`` and ``pitch_m`` (config.buildings.pack_terrace_row) every
    place in the row is that prefab at that distance instead.
    """
    import math

    from config.buildings import terrace_row_prefab, terrace_row_width_m, terrace_row_yaw

    box_long, box_short = entry["footprint_box_m"]
    bearing = float(entry["footprint_bearing_deg"])
    yaw = terrace_row_yaw(bearing)
    step = pitch_m or terrace_row_width_m()    # party walls touch
    lon0, lat0 = entry["center"]
    m_lon = 111320.0 * math.cos(math.radians(lat0))
    m_lat = 110540.0
    t = math.radians(bearing)
    ux, uz = math.sin(t), math.cos(t)          # along the row (east, north)
    vx, vz = uz, -ux                           # across it
    out = []
    for k in range(n):
        d = (k - (n - 1) / 2.0) * step
        cx, cz = ux * d, uz * d
        corners = []
        for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
            ex = cx + sa * step / 2 * ux + sc * box_short / 2 * vx
            nz = cz + sa * step / 2 * uz + sc * box_short / 2 * vz
            corners.append([lon0 + ex / m_lon, lat0 + nz / m_lat])
        out.append({
            **entry,
            "row_index": k,
            "row_count": n,
            "center": [lon0 + cx / m_lon, lat0 + cz / m_lat],
            "rotation_deg": yaw,
            "enfusion_prefab": prefab or terrace_row_prefab(entry.get("osm_id"), k),
            "footprint_area_m2": entry["footprint_area_m2"] / n,
            "footprint_bbox_m2": step * box_short,
            "footprint_box_m": [max(step, box_short), min(step, box_short)],
            "geometry": {"type": "Polygon", "coordinates": [corners]},
        })
    return out


def _footprint_box(poly_m) -> tuple[float, float, float, float]:
    """Oriented bounding rectangle of a footprint already in metres.

    Returns ``(area, long side, short side, bearing)``. ``bearing`` is the
    compass bearing of the long side in degrees, clockwise from north, in
    [0, 180): x is east and y north, as in the local metric frame the
    caller builds (and as terrain x/z are). One side of a minimum rotated
    rectangle lies along a wall of the footprint, so this is a wall
    direction, chosen from the box rather than from the single longest
    edge, which on an L or a notched outline can be a short one.

    A square box has no long side; then the side whose bearing is in
    [0, 90) is taken, so the result is still deterministic.
    """
    from shapely import oriented_envelope

    envelope = oriented_envelope(poly_m)
    if envelope.geom_type != "Polygon" or envelope.area <= 0:
        return 0.0, 0.0, 0.0, 0.0
    (x0, y0), (x1, y1), (x2, y2) = list(envelope.exterior.coords)[:3]
    a = float(np.hypot(x1 - x0, y1 - y0))
    b = float(np.hypot(x2 - x1, y2 - y1))
    bearing_a = float(np.degrees(np.arctan2(x1 - x0, y1 - y0))) % 180.0
    bearing_b = float(np.degrees(np.arctan2(x2 - x1, y2 - y1))) % 180.0
    if abs(a - b) <= 1e-6 * max(a, b):
        bearing = bearing_a if bearing_a < 90.0 else bearing_b
    else:
        bearing = bearing_a if a > b else bearing_b
    return float(envelope.area), max(a, b), min(a, b), bearing % 180.0


def extract_all_features(
    osm_data: dict, country_code: str, job = None, buildings: dict | None = None,
) -> dict:
    """
    Extract all features from OSM data.

    Args:
        osm_data: Dict with roads, water, forests, buildings, land_use
        country_code: ISO country code
        job: Optional MapGenerationJob for logging
        buildings: an ``extract_building_features`` result to reuse. The
            pipeline extracts buildings before the heightmap (issue #309)
            and passes them back in here, so they are not extracted twice
            and the layer places the buildings the ground was levelled for.

    Returns:
        Dict with all extracted features
    """
    if job:
        job.add_log("Extracting water features...")
    water = extract_water_features(osm_data.get("water", {}), country_code, job)

    if job:
        job.add_log("Extracting forest features...")
    forests = extract_forest_features(osm_data.get("forests", {}), country_code, job)

    if buildings is None:
        if job:
            job.add_log("Extracting building features...")
        buildings = extract_building_features(osm_data.get("buildings", {}), country_code, job)

    summary = {
        "lakes": water["stats"].get("lakes", 0),
        "rivers": water["stats"].get("rivers", 0),
        "forest_areas": forests["stats"].get("total_areas", 0),
        "buildings": buildings["stats"].get("total", 0),
        # #310: buildings skipped because their prefab would stand inside
        # another's. None when the pass did not run.
        "building_overlaps": buildings["stats"].get("overlaps"),
        # #622: buildings skipped because their prefab would stand in water.
        # None when the pass did not run.
        "buildings_in_water": buildings["stats"].get("in_water"),
        # #726: buildings skipped because their prefab's box would stand on
        # a built road. None when the pass did not run.
        "buildings_on_roads": buildings["stats"].get("on_roads"),
        # #843: houses moved off a road, given a smaller model, left out or
        # still on a footway. None when no house stood on one.
        "buildings_off_roads": buildings["stats"].get("off_roads"),
        # #397: Swedish buildings from Lantmäteriet Byggnader. None elsewhere.
        "buildings_lm": _lm_building_summary(
            buildings.get("buildings") or [], (osm_data.get("buildings") or {}).get("lm_stats"),
        ),
    }
    if buildings["stats"].get("terrace_rows"):
        # #574: terrace units merged into rows; only on a map that has some.
        summary["terrace_rows"] = buildings["stats"]["terrace_rows"]

    if job:
        job.add_log(
            f"Extracted {summary['lakes']} lakes, {summary['rivers']} rivers, "
            f"{summary['forest_areas']} forests, {summary['buildings']} buildings",
            "success"
        )

    return {
        "water": water,
        "forests": forests,
        "buildings": buildings,
        "summary": summary,
    }
