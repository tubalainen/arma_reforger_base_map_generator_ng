"""
Forest classification and the Enfusion forest generators that go with it.

A forest polygon becomes a closed spline with a ``ForestGeneratorEntity``
child. Which generator is decided here, by forest type. Every path below has
its own resource GUID, read from the game's resource database and checked
against it by ``tests/test_vanilla_resources.py``: a child written with any
other GUID creates no entity and logs nothing (issue #198).

**A generator in a layer is not a forest.** It loads empty and builds its
trees only when Workbench calls ``OnShapeChanged`` on it (issue #308,
contract §11.22 and §11.26). Measured with a Workbench plugin making that
call; nothing here plants a tree.
"""

from __future__ import annotations

FOREST_GENERATOR_CLASS = "ForestGeneratorEntity"

_FG = "Prefabs/WEGenerators/Forest/"
_BL = "Prefabs/WEGenerators/Brushland/"

# path -> the file's own resource GUID (game 1.9.0.42).
FOREST_PREFAB_GUIDS: dict[str, str] = {
    _FG + "FG_Forest_Pine1.et": "37C347EECE844530",
    _FG + "FG_Forest_Spruce1.et": "C110BC1515DDFD3F",
    _FG + "FG_Forest_PineSpruce1.et": "C5E4EE4A741A0715",
    _FG + "FG_Forest_Birch.et": "850A42E16C5B104D",
    _FG + "FG_Forest_MixedBirchPine.et": "D4C95C81E4274092",
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et": "5A5A06188A91D905",
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Betula_Mix_50.et": "0C3BD9F01AF7140A",
    _FG + "FG_Forest_Pioneer_BirchSpruce1.et": "CCD82E9DD6A982A6",
    # #316: scrub and heath.
    _BL + "FG_Brushland_Sparse.et": "EBD3B60C5329E2BF",
    _FG + "FG_Brushland_JuniperusPinusWeathered_2.et": "D865067362ABB9BE",
}

# path -> (objects per hectare, what it placed), read from the trees each
# generator baked into the layer when built headless on a real map
# (Lillehammer, Workbench 1.9.0.42, #308). The three generators in use were
# built twice, on different polygons: once 12 polygons each, once as this
# table assigns them (5, 16 and 60 polygons). Both results are given, so the
# spread is visible; the other five were built once. The setup guide prints
# the rows of the generators in use.
FOREST_GENERATOR_MEASURED: dict[str, tuple[str, str]] = {
    _FG + "FG_Forest_Pine1.et": ("614", "pine 36 %, hazel bushes 37 %, birch 26 %"),
    _FG + "FG_Forest_Spruce1.et": ("482", "spruce 42 %, hazel bushes 31 %, birch 26 %"),
    _FG + "FG_Forest_PineSpruce1.et": (
        "611", "hazel bushes 36 %, birch 27 %, spruce 23 %, pine 14 %"),
    _FG + "FG_Forest_Birch.et": ("416 to 515", "birch 58 to 72 %, hazel bushes 28 to 42 %"),
    _FG + "FG_Forest_MixedBirchPine.et": (
        "478", "hazel bushes 61 %, birch 27 %, pine 12 %"),
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et": (
        "452 to 555", "spruce 61 to 67 %, pine 22 to 28 %, birch 6 to 7 %"),
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Betula_Mix_50.et": (
        "422", "spruce 89 %, birch 8 %"),
    _FG + "FG_Forest_Pioneer_BirchSpruce1.et": (
        "373 to 415", "birch 66 to 71 %, spruce 25 to 27 %, hazel bushes 3 to 4 %"),
    # #316, two bakes of about 8 polygons pooled, trees and bushes only.
    _BL + "FG_Brushland_Sparse.et": (
        "219", "raspberry 66 %, hazel 12 %, wild rose 8 %, birch 8 %, pine 5 %"),
    _FG + "FG_Brushland_JuniperusPinusWeathered_2.et": (
        "190", "juniper 50 %, birch 20 %, pine 18 %, hazel 7 %, wild rose 5 %"),
}

# forest_type -> generator. Keys come from forest_type_from_osm().
# Scrub and heath (#316): vanilla brushland generators, chosen by the owner
# 2026-12-08 from 23 that were built and measured.
KNOWN_FOREST_PREFABS: dict[str, str] = {
    "coniferous": _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et",
    "deciduous": _FG + "FG_Forest_Birch.et",
    "mixed": _FG + "FG_Forest_Pioneer_BirchSpruce1.et",
    "scrub": _BL + "FG_Brushland_Sparse.et",
    "heath": _FG + "FG_Brushland_JuniperusPinusWeathered_2.et",
}


def generator_child_reference(path: str | None) -> tuple[str, str] | None:
    """``(entity class, resource GUID)`` for a generator prefab path, or
    ``None`` when the path has no measured GUID. ``None`` means: do not
    write it."""
    guid = FOREST_PREFAB_GUIDS.get(path or "")
    if guid:
        return FOREST_GENERATOR_CLASS, guid
    # #492: lake generators hang under their spline the same way.
    from config.lakes import LAKE_GENERATOR_CLASS, LAKE_PREFAB_GUIDS
    guid = LAKE_PREFAB_GUIDS.get(path or "")
    if guid:
        return LAKE_GENERATOR_CLASS, guid
    return None


def validate_forest_prefab(forest_type: str | None) -> str | None:
    """
    Return the FG_*.et path for a forest type, or None if the type has no
    generator. None means the forest stays an outline.
    """
    if not forest_type:
        return None
    return KNOWN_FOREST_PREFABS.get(forest_type)


def forest_type_from_osm(props: dict) -> str:
    """
    Map raw OSM feature properties to a forest_type catalog key.

    Mirrors the classification logic in feature_extractor.extract_forest_features
    so the vegetation-layer emitter and the feature extractor agree on type names.
    """
    leaf_type = props.get("leaf_type", "")
    area_type = props.get("type", "")
    if leaf_type == "needleleaved":
        return "coniferous"
    if leaf_type == "broadleaved":
        return "deciduous"
    if leaf_type == "mixed":
        return "mixed"
    if area_type == "scrub":
        return "scrub"
    if area_type == "heath":
        return "heath"
    return "mixed"
