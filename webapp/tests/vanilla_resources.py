"""
Ground truth for the vanilla resources the generator references.

Every prefab, material and config the generated project points at is a
``{GUID}path`` pair owned by the game. Until v1.18.5 those values were
checked by reading Workbench-saved ``.layer`` files out of public mod
repositories. The game ships something better: ``addons/data/
resourceDatabase.rdb``, the engine's own path -> GUID index.

This module reads that file, collects what ``config/`` references, and keeps
a trimmed snapshot (``fixtures/vanilla_resources.json``) so the comparison
also runs where no game is installed: CI, the Docker image.

    # verify config against an installed game
    python -m tests.vanilla_resources --game-dir "<...>/Arma Reforger"

    # refresh the snapshot after a game update
    python -m tests.vanilla_resources --game-dir "<...>/Arma Reforger" --write

``--game-dir`` defaults to the ``REFORGER_GAME_DIR`` environment variable.

Not runtime code: nothing under ``services/`` imports it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

SNAPSHOT_PATH = Path(__file__).parent / "fixtures" / "vanilla_resources.json"
GAME_DIR_ENV = "REFORGER_GAME_DIR"

# Path of the base-game database inside an install, and of the game exe
# whose version resource names the build the snapshot came from.
RDB_RELATIVE_PATH = Path("addons") / "data" / "resourceDatabase.rdb"
GAME_EXE_NAME = "ArmaReforgerSteam.exe"

# Terrain surface materials live in one flat directory. The snapshot keeps
# the whole listing (51 files in 1.9.0.37), not just the ones we map, so a
# future mapping change can be checked without the game installed.
SURFACE_DIR = "Terrains/Common/Surfaces/"

# The Rally DLC is a separate, paid addon. A generated project depends on
# the base game only, so nothing from it may ever be referenced.
RALLY_ADDON_GUID = "6566A2D70498DA6B"
RALLY_PATH_MARKERS = ("RallyLibrary/", "Rally_")

# A parse that silently finds nothing would make every check vacuous, so
# parse_rdb refuses to return unless it sees a plausible database: the real
# one holds ~100,000 files, and this pair has been stable since the terrain
# prefab was first captured (v1.5.0).
_MIN_FILE_ENTRIES = 50_000
_ANCHOR = (
    "Prefabs/World/DefaultWorld/GenericTerrain_Default.et",
    "221ABC927C672E4E",
)

_GUID_PATH = re.compile(r"^\{([0-9A-F]{16})\}(.+)$")

# One database entry, as observed in 1.9 builds (the format is not
# documented by Bohemia):
#
#   u32 LE   length of the path, including its terminating NUL
#   bytes    the path, relative to the addon root, NUL-terminated
#   u8       5 = directory, 6 = file
#   5 bytes  (unused here)
#   u64 LE   the resource GUID, which Enfusion prints everywhere else as
#            16 hex digits, most significant first
#
# The regex finds candidates; the length prefix is what confirms one.
_RDB_ENTRY = re.compile(rb"([\x20-\x7e]{2,400})\x00([\x05\x06]).{5}(.{8})", re.S)
_RDB_KIND_FILE = 6


class ResourceDatabaseError(RuntimeError):
    """The file is not a resource database this parser understands."""


def parse_rdb_entries(rdb_path: Path | str) -> dict[str, str]:
    """``{path: GUID}`` for every file in any ``resourceDatabase.rdb``.

    The format reader on its own, for a database that is not the base
    game's (a Workshop addon's has a few hundred entries and no terrain
    prefab). It cannot tell a changed format from a small addon, so the
    caller has to assert that what it looks for is present.
    """
    blob = Path(rdb_path).read_bytes()
    if blob[:4] != b"FORM" or blob[8:12] != b"RDBC":
        raise ResourceDatabaseError(
            f"{rdb_path}: not an Enfusion resource database "
            f"(header {blob[:12]!r}, expected FORM....RDBC)"
        )

    files: dict[str, str] = {}
    for match in _RDB_ENTRY.finditer(blob):
        start = match.start()
        if start < 4:
            continue
        path = match.group(1)
        (declared_len,) = struct.unpack_from("<I", blob, start - 4)
        if declared_len != len(path) + 1:
            continue
        if match.group(2)[0] != _RDB_KIND_FILE:
            continue
        (guid,) = struct.unpack("<Q", match.group(3))
        files[path.decode("ascii")] = f"{guid:016X}"
    return files


def parse_rdb(rdb_path: Path | str) -> dict[str, str]:
    """Return ``{path: GUID}`` for every file in the base game's
    ``resourceDatabase.rdb``, refusing a result that does not look like it."""
    files = parse_rdb_entries(rdb_path)

    if len(files) < _MIN_FILE_ENTRIES:
        raise ResourceDatabaseError(
            f"{rdb_path}: parsed only {len(files)} file entries, expected at "
            f"least {_MIN_FILE_ENTRIES}. The database format has probably "
            "changed; re-derive the entry layout before trusting any result."
        )
    anchor_path, anchor_guid = _ANCHOR
    if files.get(anchor_path) != anchor_guid:
        raise ResourceDatabaseError(
            f"{rdb_path}: anchor {anchor_path} resolved to "
            f"{files.get(anchor_path)!r}, expected {anchor_guid}. Either the "
            "format changed or Bohemia re-registered the terrain prefab; "
            "both need a human before anything else is believed."
        )
    return files


def read_game_version(game_dir: Path | str) -> str:
    """ProductVersion of the game exe, or ``"unknown"``.

    Read straight out of the PE version resource (a UTF-16 key/value block)
    so the helper needs nothing beyond the standard library.
    """
    exe = Path(game_dir) / GAME_EXE_NAME
    try:
        data = exe.read_bytes()
    except OSError:
        return "unknown"
    key = "ProductVersion".encode("utf-16-le")
    at = data.find(key)
    if at < 0:
        return "unknown"
    tail = data[at + len(key): at + len(key) + 80].decode("utf-16-le", "ignore")
    found = re.search(r"\d+(?:\.\d+){2,3}", tail)
    return found.group(0) if found else "unknown"


def _split(reference: str) -> tuple[str, str]:
    match = _GUID_PATH.match(reference)
    if not match:
        raise ValueError(f"not a {{GUID}}path reference: {reference!r}")
    return match.group(2), match.group(1)


def collect_config_references() -> dict[str, str | None]:
    """Every vanilla resource ``config/`` names, as ``{path: GUID or None}``.

    ``None`` marks a path the generator names without a GUID (the
    alternative surface materials, which the user picks in the Resource
    Browser, and prefabs that are catalogued but not emitted). Such a path
    must still exist.

    Paths come out through the same functions the emitters use, so a
    reference that is built wrongly is caught as well as one that is typed
    wrongly.
    """
    from config import buildings, enfusion, forest_trees, forests, roads

    refs: dict[str, str | None] = {}

    def add(path: str, guid: str | None) -> None:
        known = refs.get(path)
        if known is not None and guid is not None and known != guid:
            raise AssertionError(
                f"config names {path} with two GUIDs: {known} and {guid}"
            )
        refs[path] = guid if guid is not None else known

    for key, path in enfusion.WORLD_PREFABS.items():
        add(path, enfusion.WORLD_PREFAB_GUIDS.get(key))

    # The scenario sub-scene's entities (#319).
    for key, path in enfusion.SCENARIO_PREFABS.items():
        add(path, enfusion.SCENARIO_PREFAB_GUIDS[key])
    add(enfusion.SCENARIO_SYSTEMS_CONFIG, enfusion.SCENARIO_SYSTEMS_CONFIG_GUID)

    for path in set(enfusion.AMBIENT_SOUND_PREFABS.values()):
        add(path, enfusion.AMBIENT_SOUND_PREFAB_GUIDS.get(path))

    for reference in (
        enfusion.WORLD_ENV_SKY_PRESET,
        *enfusion.WORLD_ENV_PLANET_PRESET,
        enfusion.WORLD_ENV_CLOUDS_PRESET,
        enfusion.WORLD_ENV_LENS_FLARES_CONFIG,
    ):
        add(*_split(reference))

    # Every GUID'd building path, not only the category defaults: since
    # #214/#293 the size ladders offer prefabs that are no category's
    # default (Shed_01 for building=yes, the cowsheds, the factory hall).
    #
    # Object-pack rows (#309) are left out: they are a Workshop addon's
    # resources, not the game's, and are pinned to their own database
    # snapshot by test_object_pack_sfp.py.
    for path in (set(buildings.KNOWN_BUILDING_PREFABS.values()) | set(
        buildings.BUILDING_PREFAB_GUIDS
    )) - set(buildings.BUILDING_PREFAB_ADDON):
        resolved = buildings.building_prefab_reference(path)
        add(path, resolved[1] if resolved else None)

    # #883: the ruins "Ruins only" writes in place of the buildings. The
    # base game's only; a pack's ruins are that addon's resources.
    from config import building_ruins

    for path, guid in building_ruins.BUILDING_RUIN_GUIDS.items():
        if path not in building_ruins.BUILDING_RUIN_ADDON:
            add(path, guid)

    for name in roads.KNOWN_ROAD_PREFABS:
        reference = roads.fully_qualified_road_prefab(name)
        if reference is None:
            raise AssertionError(f"road prefab {name} has no GUID")
        add(*_split(reference))

    # #334: the pipe under a ditch entrance.
    add(roads.ROAD_CULVERT_PREFAB, roads.ROAD_CULVERT_PREFAB_GUID)
    add(roads.ROAD_CULVERT_LARGE_PREFAB, roads.ROAD_CULVERT_LARGE_PREFAB_GUID)

    # #377: the base game's give-way triangle among the pack's road signs.
    from config import road_signs
    for path in road_signs.SIGN_BASE_GAME:
        add(path, road_signs.SIGN_PREFAB_GUIDS[path])

    # #590: the white edge post along the major roads.
    from config import road_delineators

    add(road_delineators.DELINEATOR_PREFAB.path, road_delineators.DELINEATOR_PREFAB.guid)

    # #893: the cliffs across the roads that leave the map.
    from config import edge_barriers

    for piece in edge_barriers.EDGE_BARRIER_PIECES:
        add(piece.path, piece.guid)

    # #375: the bridge decks and the pillars under their joints.
    from config import bridges

    for piece in (*bridges.BRIDGE_DECKS, *bridges.BRIDGE_PILLARS,
                  *bridges.BRIDGE_DECK_BASE.values()):
        add(piece.path, piece.guid)
    # #385: the railing laid again where two decks meet.
    add(bridges.BRIDGE_RAILING_PATH, bridges.BRIDGE_RAILING_GUID)
    add(bridges.BRIDGE_RAILING_POST_PATH, bridges.BRIDGE_RAILING_POST_GUID)

    # #390: masts, communication towers and boulders.
    from config import landmarks

    for piece in landmarks.LANDMARK_PREFABS.values():
        add(piece.path, piece.guid)

    # #658: the texture presets the preview picture's .edds.meta names.
    from config import mission_preview

    for _, path, guid in mission_preview.TEXTURE_PRESETS:
        add(path, guid)

    # #481: hay bales on cut stubble fields.
    from config import hay_bales

    for prefab in hay_bales.BALE_PREFABS.values():
        add(prefab.path, prefab.guid)

    # #566: graves, headstones, play equipment and the cemeteries' trees.
    from config import land_use_sites

    for prefab in (*land_use_sites.GRAVE_FRAMES.values(), *land_use_sites.GRAVE_STONES.values(),
                   *land_use_sites.PLAY_PIECES.values(), land_use_sites.SHED,
                   land_use_sites.GOAL_POST):
        add(prefab.path, prefab.guid)
    for kind in land_use_sites.CEMETERY_TREE_SPECIES:
        add(kind.path, kind.guid)

    # #422: the granite stones scattered over the land.
    from config import stones

    for prefab in stones.STONE_PREFABS.values():
        add(prefab.path, prefab.guid)

    # Forest decoration phase 2: hunting gear, anthills, traps, timber stacks.
    from config import forest_furniture

    for prefab in forest_furniture.FURNITURE_PREFABS.values():
        add(prefab.path, prefab.guid)

    # #425: runway markings and lights.
    from config import runway_furniture

    for piece in (*runway_furniture.RUNWAY_FURNITURE.values(),
                  *runway_furniture.RUNWAY_DIGITS):
        add(piece.path, piece.guid)
    # #462: the edge line round the paved airfield.
    add(runway_furniture.RUNWAY_BORDER_PATH, runway_furniture.RUNWAY_BORDER_GUID)
    add(runway_furniture.RUNWAY_EDGE_LINE_PATH, runway_furniture.RUNWAY_EDGE_LINE_GUID)
    for path, guid, _, _ in runway_furniture.SKID_MARKS_PREFABS.values():
        add(path, guid)

    # Forest generators (#308): every catalogued file with its GUID, and
    # every path a forest type maps to, which must be one of them.
    for path, guid in forests.FOREST_PREFAB_GUIDS.items():
        add(path, guid)
    for path in forests.KNOWN_FOREST_PREFABS.values():
        add(path, forests.FOREST_PREFAB_GUIDS.get(path))

    # #492: the lake generator every standing water spline gets.
    from config import lakes
    for path, guid in lakes.LAKE_PREFAB_GUIDS.items():
        add(path, guid)
    for path in lakes.KNOWN_LAKE_PREFABS.values():
        add(path, lakes.LAKE_PREFAB_GUIDS.get(path))

    # #569: the river generator every wet stretch of a stream gets.
    from config import rivers
    for path, guid in rivers.RIVER_PREFAB_GUIDS.items():
        add(path, guid)

    # #308: every tree and bush the planter writes under a forest generator.
    for recipe in forest_trees.FOREST_RECIPES.values():
        for kind in recipe.species:
            add(kind.path, kind.guid)

    # #316: the line generators, what they and the single and orchard
    # trees are planted with.
    for path, guid in forest_trees.TREE_LINE_PREFAB_GUIDS.items():
        add(path, guid)
    for path in forest_trees.TREE_LINE_PREFABS.values():
        add(path, forest_trees.TREE_LINE_PREFAB_GUIDS.get(path))
    for recipe in forest_trees.TREE_LINE_RECIPES.values():
        for kind in recipe.species:
            add(kind.path, kind.guid)
    for kind in (
        *forest_trees.SINGLE_TREE_SPECIES,
        *forest_trees.SINGLE_TREE_SPECIES_NEEDLELEAVED,
        *forest_trees.ORCHARD_SPECIES,
        *forest_trees.EDGE_SHRUB_SPECIES,     # #392
    ):
        add(kind.path, kind.guid)

    # #466: what grows in the gardens round houses.
    from config import gardens

    for kind in (
        *gardens.GARDEN_FRUIT_SPECIES, *gardens.GARDEN_BUSH_SPECIES,
        *gardens.GARDEN_YARD_TREE_SPECIES, *gardens.GARDEN_NETTLE_SPECIES,
        *(v.kind for v in gardens.GARDEN_VEGETABLES),
    ):
        add(kind.path, kind.guid)

    # #479: what grows round farm buildings and works.
    from config import yard_planting

    for kind in (
        *(k for kinds in yard_planting.YARD_TREE_SPECIES.values() for k in kinds),
        *(k for kinds in yard_planting.YARD_BUSH_SPECIES.values() for k in kinds),
        *(k for kinds in yard_planting.YARD_PLANT_SPECIES.values() for k in kinds),
        *yard_planting.YARD_FRUIT_SPECIES,
    ):
        add(kind.path, kind.guid)

    # #480: the shrub lines along roads, ponds, railways and poles.
    from config import shrub_lines

    for kind in (*shrub_lines.ROAD_SPECIES, *shrub_lines.POND_SPECIES):
        add(kind.path, kind.guid)

    # #600: reeds and bank plants along the water of streams and rivers.
    from config import river_banks

    for kind in (*river_banks.RIVER_REED_SPECIES, *river_banks.RIVER_BANK_SPECIES):
        add(kind.path, kind.guid)

    # #636: what grows in a power line's corridor through forest.
    from config import power_corridors

    for kind in power_corridors.CORRIDOR_SPECIES:
        add(kind.path, kind.guid)

    # Forest decoration, phase 1: dead wood and understory.
    from config import forest_decor

    for kind in (
        *(k for kinds in forest_decor.STUMP_SPECIES.values() for k in kinds),
        *(k for kinds in forest_decor.DEAD_SPECIES.values() for k in kinds),
        *(live for swaps in forest_decor.DEAD_SWAP.values() for live, _ in swaps.values()),
        *(t.kind for kinds in forest_decor.FALLEN_TREE_KINDS.values() for t in kinds),
        *forest_decor.LOG_KINDS,
        *(k for kinds in forest_decor.BRANCH_PILE_KINDS.values() for k in kinds),
        *forest_decor.HAZEL_SPECIES,
        *forest_decor.RASPBERRY_SPECIES,
    ):
        add(kind.path, kind.guid)
    for swaps in forest_decor.DEAD_SWAP.values():
        for reference in swaps:
            add(*_split(reference))

    # #389: the wall generators and every piece they lay.
    from config import barriers

    for family in barriers.FAMILIES.values():
        add(family.generator_path, family.generator_guid)
        pieces = [p for g in family.groups for p in g.pieces]
        pieces += [p for p in (family.first, family.last) if p is not None]
        for piece in pieces:
            add(piece.path, piece.guid)

    # #490: the place-name location prefabs.
    from config import place_names

    for location in place_names.LOCATION_PREFABS.values():
        add(location.path, location.guid)

    # Plan 5 C (#572): the gate, guard post, bunkers and range building.
    from config import military

    for prefab in (military.BAR_GATE, military.GUARD_POST, *military.BUNKER_POINT_PREFABS,
                   *(p for rung in military.BUNKER_LADDER for p in rung), military.RANGE_TOWER):
        add(prefab.path, prefab.guid)

    # #305: the mapped materials carry a GUID; the alternatives are paths only.
    for material in surface_material_paths():
        add(material, enfusion.SURFACE_MATERIAL_GUIDS.get(material))

    return refs


def surface_material_paths() -> list[str]:
    """Addon-relative path of every surface ``.emat`` the generator maps.

    ``SURFACE_MATERIAL_BASE`` is spelled the way the Resource Browser shows
    it, with the addon's display name in front; the database has no such
    prefix.
    """
    from config import enfusion

    names: set[str] = set(enfusion.SURFACE_MATERIAL_MAP.values())
    for alternatives in enfusion.SURFACE_MATERIAL_ALTERNATIVES.values():
        names.update(alternatives)
    prefix = "ArmaReforger/"
    return sorted(
        name[len(prefix):] if name.startswith(prefix) else name for name in names
    )


def load_snapshot() -> dict:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def build_snapshot(game_dir: Path | str) -> dict:
    """Snapshot of an installed game, trimmed to what ``config/`` references."""
    database = parse_rdb(Path(game_dir) / RDB_RELATIVE_PATH)
    references = collect_config_references()
    missing = sorted(path for path in references if path not in database)
    if missing:
        raise ResourceDatabaseError(
            "config references resources this game build does not have; fix "
            "config before writing a snapshot:\n  " + "\n  ".join(missing)
        )
    return {
        "game_version": read_game_version(game_dir),
        "source": RDB_RELATIVE_PATH.as_posix(),
        "resources": {path: database[path] for path in sorted(references)},
        "surface_materials": sorted(
            path[len(SURFACE_DIR):]
            for path in database
            if path.startswith(SURFACE_DIR)
            and path.endswith(".emat")
            and "/" not in path[len(SURFACE_DIR):]
        ),
    }


def compare(references: dict[str, str | None], truth: dict[str, str]) -> list[str]:
    """Human-readable mismatches between ``references`` and ``truth``.

    Paths are compared exactly, case included: Workbench writes the path as
    stored, and a reference that differs only in case is still not what a
    saved layer would contain.
    """
    by_guid = {guid: path for path, guid in truth.items()}
    problems: list[str] = []
    for path, guid in sorted(references.items()):
        actual = truth.get(path)
        if actual is None:
            hint = f"; that GUID belongs to {by_guid[guid]}" if guid in by_guid else ""
            problems.append(f"missing path: {path}{hint}")
        elif guid is not None and actual != guid:
            problems.append(f"wrong GUID: {path} is {actual}, config says {guid}")
    return problems


def read_pak_files(game_dir: Path | str, wanted: set[str],
                   fold_case: bool = False) -> dict[str, bytes]:
    """The base game's files at the ``wanted`` paths, read out of its
    ``addons/data/*.pak`` (FORM/PAC1: a ``FILE`` chunk holds the tree; a dir
    entry is ``u8 0, u8 len, name, u32 count``, a file entry ``u8 1, u8 len,
    name, u32 offset, u32 csize, u32 usize`` and 12 more bytes; zlib when
    ``csize != usize``). Read-only, standard library only.

    ``fold_case``: match the paths without regard to case and key the result
    by the lower-case path (a prefab names its parent as its author typed
    it, which is not always how the file is stored)."""
    import mmap
    import zlib

    if fold_case:
        wanted = {path.lower() for path in wanted}
    found: dict[str, bytes] = {}
    for pak in sorted((Path(game_dir) / "addons" / "data").glob("*.pak")):
        with open(pak, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
            off = 12
            while m[off:off + 4] != b"FILE":
                off += 8 + struct.unpack(">I", m[off + 4:off + 8])[0]
            size = struct.unpack(">I", m[off + 4:off + 8])[0]
            tree = m[off + 8:off + 8 + size]

            def walk(p: int, prefix: str) -> int:
                kind, n = tree[p], tree[p + 1]
                name = tree[p + 2:p + 2 + n].decode("utf-8")
                p += 2 + n
                full = (prefix + "/" + name).lstrip("/") if name else prefix
                if kind == 0:
                    count = struct.unpack("<I", tree[p:p + 4])[0]
                    p += 4
                    for _ in range(count):
                        p = walk(p, full)
                    return p
                o, cs, us = struct.unpack("<3I", tree[p:p + 12])
                key = full.lower() if fold_case else full
                if key in wanted:
                    data = m[o:o + cs]
                    found[key] = data if cs == us else zlib.decompress(data)
                return p + 24

            walk(0, "")
    return found


def road_entity_children(game_dir: Path | str, prefabs: dict[str, str]) -> dict:
    """For each road prefab (name -> its ``PrefabLibrary`` path), what the
    game says about the RoadEntity child a built road overrides (#353):
    ``(child ID, first two point names)`` from the ``Prefabs/WEGenerators``
    base it inherits, or a problem string when the chain is not as measured
    (the library prefab overriding the child, a missing file or child)."""
    base = {
        name: path.replace(
            "PrefabLibrary/DefaultLibrary/Generators/", "Prefabs/WEGenerators/"
        )
        for name, path in prefabs.items()
    }
    files = read_pak_files(game_dir, set(prefabs.values()) | set(base.values()))
    out: dict = {}
    for name, path in prefabs.items():
        lib, root = files.get(path), files.get(base[name])
        if lib is None or root is None:
            out[name] = f"missing in the game data: {path if lib is None else base[name]}"
            continue
        lib_text, root_text = lib.decode("utf-8"), root.decode("utf-8")
        if "RoadEntity" in lib_text or base[name] not in lib_text:
            out[name] = f"{path} no longer just inherits {base[name]}"
            continue
        at = root_text.find("RoadEntity {")
        child = root_text[at:] if at >= 0 else ""
        ident = re.search(r'ID "([0-9A-F]{16})"', child)
        names = re.findall(r'ShapePoint "\{([0-9A-F]{16})\}"', child)
        # A runway's child (#425) has an ID and no points at all; any other
        # road's has two, whose names the built road keeps.
        if not ident or len(names) == 1:
            out[name] = f"{base[name]} has no RoadEntity child with an ID and two points"
            continue
        out[name] = (ident.group(1), tuple(names[:2]))
    return out


_PREFAB_HEAD = re.compile(r'^(\w+)\s*(?::\s*"\{[0-9A-F]{16}\}([^"]+)")?\s*\{')
_ENTITY_FLAGS = re.compile(r"^ Flags (\S+) (\S+)", re.M)
_RUINS_PREFAB = re.compile(r'm_sRuinsPrefab "\{([0-9A-F]{16})\}([^"]+)"')
ENTITY_FLAG_RELATIVE_Y = 0x80000


def prefab_chains(game_dir: Path | str, paths: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    """For each prefab path, its chain of ``.et`` texts in the base game,
    the prefab first and its root last: ``[(path, class, text), ...]``. A
    chain stops short at a file the game's paks do not hold."""
    texts: dict[str, str] = {}
    todo = {path.lower() for path in paths}
    while todo:
        got = read_pak_files(game_dir, todo, fold_case=True)
        todo = set()
        for low, data in got.items():
            texts[low] = data.decode("utf-8", errors="replace")
            head = _PREFAB_HEAD.match(texts[low])
            parent = head.group(2).lower() if head and head.group(2) else None
            if parent and parent not in texts:
                todo.add(parent)
        todo -= set(texts)
    chains: dict[str, list[tuple[str, str, str]]] = {}
    for path in paths:
        chain, at, seen = [], path, set()
        while at and at.lower() in texts and at.lower() not in seen:
            seen.add(at.lower())
            head = _PREFAB_HEAD.match(texts[at.lower()])
            if not head:
                break
            chain.append((at, head.group(1), texts[at.lower()]))
            at = head.group(2)
        chains[path] = chain
    return chains


def chain_relative_y(chain: list[tuple[str, str, str]]) -> bool:
    """Whether a prefab ends up with ``EntityFlags.RELATIVE_Y``: each file's
    entity-level ``Flags <set> <clear>`` applied from the root down."""
    flags = 0
    for _path, _cls, text in reversed(chain):
        found = _ENTITY_FLAGS.search(text)
        if found:
            flags |= int(found.group(1), 0)
            flags &= ~int(found.group(2), 0)
    return bool(flags & ENTITY_FLAG_RELATIVE_Y)


def building_ruins_in_game(game_dir: Path | str, buildings: set[str]) -> dict[str, dict | None]:
    """What the installed game says a building leaves when it collapses
    (#883): for each building prefab, ``{"ruin", "guid", "class",
    "relative_y"}`` of the ``SCR_TimedPrefab.m_sRuinsPrefab`` nearest in its
    own chain, or ``None`` for a building with none. ``ruin`` is spelled as
    the game stores the file."""
    chains = prefab_chains(game_dir, buildings)
    named: dict[str, tuple[str, str] | None] = {}
    for path, chain in chains.items():
        named[path] = next(
            ((m.group(2), m.group(1)) for _p, _c, text in chain
             if (m := _RUINS_PREFAB.search(text))), None)
    ruin_paths = {ruin for ruin in (n[0] for n in named.values() if n)}
    ruin_chains = prefab_chains(game_dir, ruin_paths)
    stored = {path.lower(): path for path in parse_rdb(Path(game_dir) / RDB_RELATIVE_PATH)}
    out: dict[str, dict | None] = {}
    for path, ref in named.items():
        if ref is None:
            out[path] = None
            continue
        chain = ruin_chains[ref[0]]
        out[path] = {
            "ruin": stored.get(ref[0].lower(), ref[0]),
            "guid": ref[1],
            "class": chain[0][1] if chain else None,
            "relative_y": chain_relative_y(chain) if chain else None,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check config/ against an installed game's resource database."
    )
    parser.add_argument("--game-dir", default=os.environ.get(GAME_DIR_ENV))
    parser.add_argument(
        "--write", action="store_true", help="rewrite the snapshot fixture"
    )
    args = parser.parse_args(argv)
    if not args.game_dir:
        parser.error(f"pass --game-dir or set {GAME_DIR_ENV}")

    database = parse_rdb(Path(args.game_dir) / RDB_RELATIVE_PATH)
    version = read_game_version(args.game_dir)
    references = collect_config_references()
    problems = compare(references, database)
    print(
        f"Arma Reforger {version}: {len(database)} files in the database, "
        f"{len(references)} referenced by config, {len(problems)} problem(s)"
    )
    for problem in problems:
        print("  " + problem)
    if problems:
        return 1
    if args.write:
        snapshot = build_snapshot(args.game_dir)
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text(
            json.dumps(snapshot, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"wrote {SNAPSHOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
