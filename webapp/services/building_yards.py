"""The ground round a building (#428): a lawn round a house, a yard of
asphalt or dirt round a shop, a works, a garage or a barn.

The owner's table is in ``config.surfaces`` (``LAWN_CATEGORIES``,
``LAWN_REACH_M``, ``YARD_SURFACES``), measured on Everon and Arland. This
module turns the map's placed buildings into polygons: each building's
measured box, turned as the layer turns it, grown by its reach. The surface
masks rasterise them on the same grid as every other feature, and the tree
planter keeps its trees off them.

A building's use is read from its ``building_type`` (the owner's table is
by use), not from ``prefab_category``, which a size rule may have changed:
a Lantmäteriet shop too big for the shop prefab is placed from the generic
ladder and still gets its asphalt.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

from config.buildings import (
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_VARIANTS,
    BUILDING_SIZE_CLASSES,
    BUILDING_TYPE_CATEGORY,
    KNOWN_BUILDING_PREFABS,
    PACK_BUILDING_SIZE_CLASSES,
    local_to_world,
    select_building_prefab,
)
from config.surfaces import (
    BUILDING_BED_M,
    FOREST_CLEARING_M,
    LAWN_CATEGORIES,
    LAWN_REACH_M,
    YARD_SURFACES,
)

logger = logging.getLogger(__name__)

# The base game's house prefabs: what the size ladder makes of a house-sized
# building, tagged or not.
_HOUSE_PREFABS: frozenset[str] = frozenset(BUILDING_SIZE_CLASSES["Building_House"])

# #479: every prefab a dwelling is drawn as: the base game's house rungs and
# farmhouse, an object pack's house rungs, and their colour variants. A
# building drawn as one of these looks like a house, whatever its tag.
def _dwelling_prefabs() -> frozenset[str]:
    houses = {"Building_House", "Building_Residential", "Building_Farmhouse"}
    out = set(BUILDING_SIZE_CLASSES["Building_House"]) | set(BUILDING_SIZE_CLASSES["Building_Residential"])
    out.add(KNOWN_BUILDING_PREFABS["Building_Farmhouse"])
    for catalogue in PACK_BUILDING_SIZE_CLASSES.values():
        for category, ladder in catalogue.items():
            if category in houses:
                out.update(ladder)
    for rep, variants in BUILDING_PREFAB_VARIANTS.items():
        if rep in out:
            out.update(variants)
    return frozenset(out)


DWELLING_PREFABS: frozenset[str] = _dwelling_prefabs()

# The emitter's box for a prefab that was never measured
# (enfusion_project_generator, #308).
_UNMEASURED_BOX_M = (12.0, 12.0)

# The surfaces a yard can be, the gravel bed under a building (#549), and the
# ground round it that has no forest floor (#861).
YARD_KINDS = ("lawn", "asphalt", "dirt", "bed", "clearing")


def use_category(building: dict) -> str:
    """The building's category by its use: ``BUILDING_TYPE_CATEGORY`` of its
    type, ``Building_Generic`` for a type the table does not know."""
    return BUILDING_TYPE_CATEGORY.get(building.get("building_type") or "yes", "Building_Generic")


def placed_as_house(building: dict) -> bool:
    """Whether the base game's size ladder makes this generic building a
    house (the village or the town house). Read from the base ladder, not
    from the prefab the building got, so an object pack does not change
    which buildings have a lawn."""
    area = building.get("footprint_bbox_m2") or 0.0
    sides = building.get("footprint_box_m") or None
    if not area or area <= 0:
        return False
    prefab = select_building_prefab(
        "Building_Generic", area, tuple(sides) if sides and sides[0] else None,
    )
    return prefab in _HOUSE_PREFABS


def drawn_as_house(building: dict) -> bool:
    """Whether the layer draws ``building`` as a dwelling (#479): its
    prefab is a house, a villa, a cottage or a farmhouse. Lantmäteriet's
    small public, business and industrial buildings take the generic ladder
    and are drawn as houses; the player sees a house."""
    return (building.get("enfusion_prefab") or "") in DWELLING_PREFABS


def _own_reach_m(building: dict, salt: str, reach: tuple[float, float]) -> float:
    """The building's own value in ``reach``, the same every run. Seeded by
    its id, or by its centre when it has none."""
    key = building.get("osm_id")
    if key is None:
        centre = building.get("center") or (0.0, 0.0)
        key = f"{float(centre[0]):.6f},{float(centre[1]):.6f}"
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    share = int.from_bytes(digest[:8], "big") / float(1 << 64)
    low, high = reach
    return low + (high - low) * share


def lawn_reach_m(building: dict) -> float:
    """How far a house's lawn reaches from its walls: its own value in
    ``LAWN_REACH_M``."""
    return _own_reach_m(building, "lawn", LAWN_REACH_M)


def forest_clearing_m(building: dict) -> float:
    """How far from its walls a building keeps the forest floor off (#861):
    its own value in ``FOREST_CLEARING_M``."""
    return _own_reach_m(building, "clearing", FOREST_CLEARING_M)


def yard_of(building: dict) -> Optional[tuple[str, float]]:
    """``(surface, reach in metres from the walls)`` of the ground round
    ``building``, or ``None`` when it keeps the ground it stands on."""
    category = use_category(building)
    # #479, owner 2026-12-14: a shop drawn as a house is a house on the map
    # and gets a house's lawn; a works drawn as a house keeps its paved yard.
    if category == "Building_Commercial" and drawn_as_house(building):
        return "lawn", lawn_reach_m(building)
    if category in YARD_SURFACES:
        return YARD_SURFACES[category]
    if category in LAWN_CATEGORIES or (
        category == "Building_Generic" and placed_as_house(building)
    ):
        return "lawn", lawn_reach_m(building)
    # #479: a building with no yard of its own (a public building, a
    # museum cottage) that is drawn as a house gets a house's lawn.
    if drawn_as_house(building):
        return "lawn", lawn_reach_m(building)
    return None


def building_box_ring(placed, prefab: Optional[str]) -> list[tuple[float, float]]:
    """The building's box as the layer places it, as four terrain-local
    (x, z) corners: the measured box of its prefab, turned by its yaw."""
    box_w, box_d = BUILDING_PREFAB_FOOTPRINT_M.get(prefab or "", _UNMEASURED_BOX_M)
    return [
        (placed.centre_x + east, placed.centre_z + north)
        for east, north in (
            local_to_world(sx * box_w / 2.0, sz * box_d / 2.0, placed.yaw_deg)
            for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        )
    ]


def yard_features(buildings: Optional[list[dict]], transformer) -> dict[str, dict]:
    """The lawns and yards of a map's buildings, as one FeatureCollection per
    surface (``YARD_KINDS``), in the transformer's projected CRS: the frame
    the surface masks rasterise in (``terrain_bounds_projected``).

    ``bed`` (#549) is the gravel under a building with a lawn or no yard,
    reaching ``BUILDING_BED_M`` from its walls; the masks start its lawn
    there. A building with an asphalt or dirt yard has no bed: the yard
    covers its box already.

    ``clearing`` (#861) is the ground round every building where the masks
    paint no forest floor.

    Only buildings the layer places: a building without a prefab gets
    nothing. Empty collections without a projected transformer.
    """
    from shapely.geometry import Polygon, mapping

    from services.building_pads import place_building

    out = {kind: {"type": "FeatureCollection", "features": []} for kind in YARD_KINDS}
    if not buildings or transformer is None or not getattr(transformer, "_use_pyproj", False):
        return out
    origin_x, origin_z = transformer._origin
    for building in buildings:
        prefab = building.get("enfusion_prefab")
        if not prefab:
            continue
        yard = yard_of(building)
        placed = place_building(building, transformer)
        if placed is None:
            continue
        ring = [(x + origin_x, z + origin_z) for x, z in building_box_ring(placed, prefab)]
        box = Polygon(ring)
        clearing = forest_clearing_m(building)
        out["clearing"]["features"].append({
            "type": "Feature",
            "geometry": mapping(box.buffer(clearing, quad_segs=4)),
            "properties": {"surface": "clearing", "reach_m": round(clearing, 2),
                           "osm_id": building.get("osm_id")},
        })
        if yard is None or yard[0] == "lawn":
            # Mitred: the bed keeps the box's square corners.
            bed = box.buffer(BUILDING_BED_M, join_style="mitre")
            out["bed"]["features"].append({
                "type": "Feature",
                "geometry": mapping(bed),
                "properties": {"surface": "bed", "reach_m": BUILDING_BED_M,
                               "osm_id": building.get("osm_id")},
            })
        if yard is None:
            continue
        surface, reach = yard
        # Its lawn covers the bed too; the masks clear the lawn off the bed.
        area = box.buffer(reach, quad_segs=4)
        if area.is_empty:
            continue
        out[surface]["features"].append({
            "type": "Feature",
            "geometry": mapping(area),
            "properties": {"surface": surface, "reach_m": round(reach, 2),
                           "osm_id": building.get("osm_id")},
        })
    counts = {kind: len(fc["features"]) for kind, fc in out.items()}
    logger.info(f"Ground round buildings (#428): {counts}")
    return out
