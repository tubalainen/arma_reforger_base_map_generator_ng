"""Place names on the in-game map and in Game Master (#490).

Every source (OSM, and a national gazetteer where one is integrated:
services.national_place_names) is reduced to ``PlaceName`` records: a name,
a kind of ``config.place_names.PLACE_KINDS``, a WGS84 point and a rank.
``plan_place_names`` puts them on the terrain: clipped to the terrain
rectangle, one per place, at most vanilla's density per kind, never two
labels on top of each other. ``location_entity_text`` writes one as the
base-game location prefab with both names set, the way Everon and Arland
name theirs (contract §11.59). Pure functions: the project generator
supplies the transformer and the terrain heights.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional

from config.place_names import (
    EDITABLE_COMMENT_COMPONENT,
    EDITABLE_COMMENT_COMPONENT_ID,
    EDITABLE_COMMENT_UIINFO_CLASS,
    EDITABLE_COMMENT_UIINFO_ID,
    LAKE_MAJOR_AREA_M2,
    LOCATION_ENTITY_CLASS,
    LOCATION_PREFABS,
    MAP_DESCRIPTOR_COMPONENT,
    MAP_DESCRIPTOR_COMPONENT_ID,
    OSM_LANDUSE_KINDS,
    OSM_MIN_AREA_M2,
    OSM_NATURAL_KINDS,
    OSM_PLACE_KINDS,
    PLACE_DEDUPE_RADIUS_M,
    PLACE_DENSITY_PER_KM2,
    PLACE_MIN_PER_KIND,
    PLACE_MIN_SPACING_M,
    PLACE_NAME_MAX_LEN,
    PLACE_POPULATION_CITY,
    PLACE_POPULATION_TOWN,
)

logger = logging.getLogger(__name__)


@dataclass
class PlaceName:
    name: str
    kind: str          # a key of LOCATION_PREFABS
    lon: float
    lat: float
    # Higher is kept first when a kind is over its cap: the source's own
    # measure of importance (population, print size, area).
    rank: float = 0.0
    source: str = "osm"
    ref: str = ""      # the source's id, for the layer comment
    # A single named stone (config.place_names, named stones): with rock
    # groups on it is a rock group, not a map name. ``kind`` is what the
    # name was before (a "-stenen" Terrängnamn is "local"), or "stone"
    # where it never was a map name (Kartverket "Stein", NLS "Kivi").
    stone: bool = False


@dataclass
class PlacedName:
    place: PlaceName
    x: float           # terrain-local metres, east
    z: float           # terrain-local metres, north


@dataclass
class PlacePlan:
    placed: list[PlacedName] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    def count(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


# --- Names --------------------------------------------------------------------

_SPACES = re.compile(r"\s+")


def clean_name(raw) -> str:
    """The name as it can stand in a quoted layer string, or "" when there
    is none. Keeps every letter (å ä ö æ ø, Sámi, Finnish) as UTF-8; drops
    control characters, the quote and backslash the layer syntax would read,
    and braces; a leading ``#`` would make the game look the text up as a
    string-table key, so it goes. Over-long names are cut at a word.
    The layer gets ``display_name``, this folded to ASCII."""
    if raw is None:
        return ""
    text = unicodedata.normalize("NFC", str(raw))
    text = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Zl", "Zp") else ch
        for ch in text
        if unicodedata.category(ch) not in ("Cf", "Co", "Cs")
    )
    text = text.replace('"', "").replace("\\", "").replace("{", "").replace("}", "")
    text = _SPACES.sub(" ", text).strip().lstrip("#").strip()
    if len(text) > PLACE_NAME_MAX_LEN:
        cut = text[:PLACE_NAME_MAX_LEN]
        if " " in cut:
            cut = cut[: cut.rfind(" ")]
        text = cut.rstrip(" -,")
    return text


# E2E 2026-12-14: Workbench and the game read a layer's quoted string as
# Latin-1, so UTF-8 "Kärneberget" showed as "KÃ¤rneberget" on the map and in
# Game Master. The owner's decision: write the letters without their marks
# (Ö as O, Å and Ä as A). Letters with no decomposition get their usual
# Latin spelling; anything left that is not ASCII is dropped.
_FOLD = str.maketrans({
    "Æ": "AE", "æ": "ae", "Ø": "O", "ø": "o", "Œ": "OE", "œ": "oe",
    "Ł": "L", "ł": "l", "Đ": "D", "đ": "d", "Ð": "D", "ð": "d",
    "Þ": "Th", "þ": "th", "ß": "ss", "ı": "i", "Ŋ": "N", "ŋ": "n",
    "’": "'", "‘": "'", "–": "-", "—": "-",
})


def display_name(raw) -> str:
    """The name as the game can show it: ``clean_name`` folded to ASCII."""
    text = clean_name(raw).translate(_FOLD)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.encode("ascii", "ignore").decode("ascii")
    return _SPACES.sub(" ", text).strip()


# --- OpenStreetMap ---------------------------------------------------------------

def _population(tags: dict) -> int:
    raw = str(tags.get("population", "")).replace(" ", "").replace(",", "").replace(".", "")
    return int(raw) if raw.isdigit() else 0


def is_stone_name(name: str) -> bool:
    """Whether ``name`` names a single natural stone (config.place_names
    STONE_NAME_ENDINGS / STONE_NAME_WORDS), never a rune stone or a
    standing stone (STONE_NAME_MONUMENT_PREFIXES)."""
    from config.place_names import (
        STONE_NAME_ENDINGS, STONE_NAME_MONUMENT_PREFIXES, STONE_NAME_WORDS,
    )

    words = re.findall(r"\w+", str(name or "").casefold())
    if not words:
        return False
    if any(w.startswith(STONE_NAME_MONUMENT_PREFIXES) for w in words):
        return False
    return words[-1].endswith(STONE_NAME_ENDINGS) or any(w in STONE_NAME_WORDS for w in words)


def osm_place_kind(tags: dict, area_m2: Optional[float] = None) -> Optional[str]:
    """The kind an OSM element names, or None when it names nothing we show."""
    place = tags.get("place", "")
    if place in OSM_PLACE_KINDS:
        kind = OSM_PLACE_KINDS[place]
        population = _population(tags)
        if kind == "village" and population >= PLACE_POPULATION_TOWN:
            kind = "town"
        if kind in ("village", "town") and population >= PLACE_POPULATION_CITY:
            kind = "city"
        return kind
    natural = tags.get("natural", "")
    if natural in OSM_NATURAL_KINDS:
        kind = OSM_NATURAL_KINDS[natural]
        if natural == "water":
            water = tags.get("water", "")
            if water in ("river", "canal", "stream", "ditch", "drain", "wastewater"):
                return None
            if water in ("wetland", "marsh", "swamp", "bog"):
                kind = "local"
            elif water in ("lagoon", "bay", "strait", "sea"):
                kind = "sea"
            elif area_m2 is not None and area_m2 >= LAKE_MAJOR_AREA_M2:
                kind = "lake_major"
        return kind
    landuse = tags.get("landuse", "")
    if landuse in OSM_LANDUSE_KINDS:
        return OSM_LANDUSE_KINDS[landuse]
    return None


def osm_is_stone(tags: dict, name: str) -> bool:
    """An OSM ``place=locality`` named as a single stone; never a mapped
    monument (``historic=*``)."""
    return (tags.get("place") == "locality" and not tags.get("historic")
            and is_stone_name(name))


def _osm_rank(kind: str, tags: dict, area_m2: Optional[float]) -> float:
    rank = float(_population(tags))
    if area_m2:
        rank = max(rank, area_m2 / 1000.0)
    if tags.get("wikidata") or tags.get("wikipedia"):
        rank += 1.0
    return rank


def places_from_osm(collection: Optional[dict]) -> list[PlaceName]:
    """``PlaceName`` records from osm_service's ``places`` collection (points
    already at their label spot; ``area_m2`` for an area)."""
    out: list[PlaceName] = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        name = clean_name(props.get("name"))
        # A database code ("N0013_Saint_Loup", seen in Normandy) is not a
        # name; no real place name has an underscore.
        if not name or "_" in name:
            continue
        tags = props.get("tags") or {}
        area = props.get("area_m2")
        kind = osm_place_kind(tags, area)
        if kind is None:
            continue
        floor = OSM_MIN_AREA_M2.get(kind)
        if area is not None and floor is not None and area < floor:
            continue
        lon, lat = geom["coordinates"][:2]
        out.append(PlaceName(
            name=name, kind=kind, lon=float(lon), lat=float(lat),
            rank=_osm_rank(kind, tags, area), source="osm",
            ref=f"osm {props.get('osm_type', '')} {props.get('osm_id', '')}".strip(),
            stone=osm_is_stone(tags, name),
        ))
    return out


# --- On the terrain ----------------------------------------------------------------

def kind_caps(width_m: float, depth_m: float) -> dict[str, int]:
    """The most names of each kind a terrain of this size keeps."""
    km2 = max(width_m, 0.0) * max(depth_m, 0.0) / 1e6
    return {
        kind: max(PLACE_MIN_PER_KIND, int(math.floor(density * km2 + 0.5)))
        for kind, density in PLACE_DENSITY_PER_KM2.items()
    }


def plan_place_names(
    places: Iterable[PlaceName], transformer, bounds: tuple[float, float],
) -> PlacePlan:
    """The names placed on the terrain, best first, and counts of what was
    left out and why (``off_terrain``, ``duplicate``, ``over_cap``,
    ``crowded``, ``unknown_kind``)."""
    import numpy as np

    plan = PlacePlan()
    width, depth = bounds
    candidates: list[PlacedName] = []
    places = list(places)
    if not places or transformer is None:
        return plan
    lons = np.array([p.lon for p in places], dtype=float)
    lats = np.array([p.lat for p in places], dtype=float)
    xs, zs = transformer.wgs84_to_local_arrays(lons, lats)
    for place, x, z in zip(places, xs, zs):
        if place.kind not in LOCATION_PREFABS:
            plan.count("unknown_kind")
            continue
        if not (math.isfinite(x) and math.isfinite(z)) or not (0.0 <= x <= width and 0.0 <= z <= depth):
            plan.count("off_terrain")
            continue
        candidates.append(PlacedName(place, float(x), float(z)))

    def importance(c: PlacedName):
        prefab = LOCATION_PREFABS[c.place.kind]
        # Stable order: kind priority, the source's rank, then the name.
        return (-prefab.priority, -c.place.rank, c.place.name, c.x, c.z)

    candidates.sort(key=importance)

    # One per place: the same spelling and kind within the kind's radius.
    unique: list[PlacedName] = []
    seen: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for c in candidates:
        key = (c.place.kind, c.place.name.casefold())
        radius = PLACE_DEDUPE_RADIUS_M.get(c.place.kind, 500.0)
        spots = seen.setdefault(key, [])
        if any(math.hypot(c.x - sx, c.z - sz) < radius for sx, sz in spots):
            plan.count("duplicate")
            continue
        spots.append((c.x, c.z))
        unique.append(c)

    caps = kind_caps(width, depth)
    taken: dict[str, int] = {}
    kept: list[PlacedName] = []
    for c in unique:
        kind = c.place.kind
        if taken.get(kind, 0) >= caps.get(kind, PLACE_MIN_PER_KIND):
            plan.count("over_cap")
            continue
        if any(math.hypot(c.x - k.x, c.z - k.z) < PLACE_MIN_SPACING_M for k in kept):
            plan.count("crowded")
            continue
        taken[kind] = taken.get(kind, 0) + 1
        kept.append(c)
    plan.placed = kept
    for c in kept:
        plan.count(f"placed_{c.place.kind}")
    return plan


# --- Layer text ----------------------------------------------------------------------

def location_entity_text(placed: PlacedName, y: float) -> str:
    """One location entity: the base prefab of its kind, with the map name
    (``SCR_MapDescriptorComponent.DisplayName``) and the Game Master label
    (``SCR_EditableCommentComponent.m_UIInfo.Name``) both set to the place's
    name. The override form is the one the game's own location prefabs use
    (contract §11.59)."""
    prefab = LOCATION_PREFABS[placed.place.kind]
    name = display_name(placed.place.name)
    comment = f"{placed.place.kind} | {placed.place.source}"
    if placed.place.ref:
        comment += f" {placed.place.ref}"
    return (
        f'{LOCATION_ENTITY_CLASS} : "{{{prefab.guid}}}{prefab.path}" {{ // {comment}\n'
        f" components {{\n"
        f'  {EDITABLE_COMMENT_COMPONENT} "{{{EDITABLE_COMMENT_COMPONENT_ID}}}" {{\n'
        f'   m_UIInfo {EDITABLE_COMMENT_UIINFO_CLASS} "{{{EDITABLE_COMMENT_UIINFO_ID}}}" {{\n'
        f'    Name "{name}"\n'
        f"   }}\n"
        f"  }}\n"
        f'  {MAP_DESCRIPTOR_COMPONENT} "{{{MAP_DESCRIPTOR_COMPONENT_ID}}}" {{\n'
        f'   DisplayName "{name}"\n'
        + (f'   MainType "{prefab.main_type_override}"\n' if prefab.main_type_override else "")
        + f"  }}\n"
        f" }}\n"
        f" coords {placed.x:.3f} {y:.3f} {placed.z:.3f}\n"
        f"}}"
    )
