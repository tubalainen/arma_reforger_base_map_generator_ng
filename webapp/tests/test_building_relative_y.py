"""Issue #306: a building's layer Y is a height above the terrain for RELATIVE_Y prefabs.

Most stock building prefabs carry ``EntityFlags.RELATIVE_Y``. For those the
engine reads the layer's ``coords`` Y as a height above the terrain, so the
entity ends up at ``terrain + Y``. The layer used to carry the terrain
altitude for every building, which put each one a full terrain height up in
the air: 42 m on average on the map it was found on, measured in Workbench
1.9.0.42 as ``GetOrigin().y - GetTerrainSurfaceY`` over 2525 buildings.

The flag is per prefab. Eleven of the twelve catalogued prefabs have it;
FactoryHall_E_01 does not and needs the altitude. Both blanket answers are
wrong, so both are tested against.

Every other buildings test runs on a transformer that returns y = 0, where
an altitude and a height above ground are the same number. That is how this
went unseen. The fixture here stands every building on ground well above 0.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.buildings import (  # noqa: E402
    BUILDING_PREFAB_ADDON,
    BUILDING_PREFAB_GUIDS,
    BUILDING_PREFAB_RELATIVE_Y,
    building_floor_lift_m,
    building_layer_y,
)

# The base game's rows. Object-pack rows (#309) share the tables and are
# pinned to their own measurement in test_object_pack_sfp.py.
BASE_PATHS = sorted(p for p in BUILDING_PREFAB_GUIDS if p not in BUILDING_PREFAB_ADDON)

HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
VILLAGE_HOUSE = (
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
)


# --- the table --------------------------------------------------------------

def test_every_prefab_with_a_guid_has_a_measured_flag():
    assert set(BUILDING_PREFAB_RELATIVE_Y) == set(BUILDING_PREFAB_GUIDS)
    assert all(isinstance(v, bool) for v in BUILDING_PREFAB_RELATIVE_Y.values())


def test_the_measured_split_is_eleven_relative_and_the_factory_hall():
    """The Workbench measurement, pinned. Changing this needs a new probe
    run, not an edit: see the provenance note in config/buildings.py."""
    absolute = {p for p, rel in BUILDING_PREFAB_RELATIVE_Y.items() if not rel}
    assert absolute == {HALL}
    # 12 measured for #214/#306, 9 more for #388, 2 halls for #413, hangar and
    # tower for #424, 10 for #564, 19 military for plan 5 C (#572), 18 shops,
    # pubs, hotels and booths for #578 (all RELATIVE_Y).
    assert len(BASE_PATHS) == 72
    assert sum(BUILDING_PREFAB_RELATIVE_Y[p] for p in BASE_PATHS) == 71


def test_layer_y_is_zero_above_ground_or_the_altitude():
    assert building_layer_y(VILLAGE_HOUSE, 48.415) == 0.0
    assert building_layer_y(HALL, 48.415) == 48.415


def test_an_unmeasured_prefab_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        building_layer_y("Prefabs/Structures/Houses/New/New_01.et", 10.0)


# --- end to end: buildings.layer on ground that is not at 0 -------------------

_BASE_ALTITUDE = 40.0


class _HillTransformer:
    """lon/lat x 1000 -> terrain x/z; the ground rises 1 m per 100 m east,
    starting at 40 m. No building in the fixture stands at altitude 0."""

    def transform_points(self, points, elevation_array=None):
        out = []
        for p in points:
            x = round(p["x"] * 1000, 3)
            out.append({"x": x, "y": _BASE_ALTITUDE + x / 100.0,
                        "z": round(p["y"] * 1000, 3)})
        return out


_BLOCK_RE = re.compile(
    r'^\w+ : "\{[0-9A-F]{16}\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n',
    re.MULTILINE,
)


def _emit_one_of_each():
    from services.enfusion_project_generator import EnfusionProjectGenerator

    paths = BASE_PATHS
    buildings = [
        {"center": [0.5 + 0.045 * i, 2.0], "enfusion_prefab": path,
         "rotation_deg": 0.0, "building_type": "yes", "name": "",
         "osm_id": 306000 + i}
        for i, path in enumerate(paths)
    ]
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
        },
        road_data={"roads": []},
        transformer=_HillTransformer(),
        elevation_array=None,
        building_data={"buildings": buildings},
    )
    gen._reset_naming_state()
    blocks = {m.group("path"): m for m in _BLOCK_RE.finditer(gen._generate_buildings_layer())}
    return paths, blocks


def test_relative_prefabs_get_zero_and_absolute_ones_the_ground_altitude():
    paths, blocks = _emit_one_of_each()

    # Presence first: all twelve were emitted, both kinds are among them, and
    # the ground under every one of them is far from 0.
    assert set(blocks) == set(paths) and len(paths) == 72
    relative = [p for p in paths if BUILDING_PREFAB_RELATIVE_Y[p]]
    absolute = [p for p in paths if not BUILDING_PREFAB_RELATIVE_Y[p]]
    assert relative and absolute

    for path in relative:
        # 0 above the ground, plus the #540 floor lift for a prefab whose
        # floor lies at its origin (the hangar, the cowsheds).
        assert float(blocks[path].group("y")) == building_floor_lift_m(path), path
    assert any(building_floor_lift_m(p) > 0 for p in relative)
    assert any(building_floor_lift_m(p) == 0 for p in relative)

    for path in absolute:
        m = blocks[path]
        ground = _BASE_ALTITUDE + (paths.index(path) * 45.0 + 500.0) / 100.0
        assert ground > 40.0
        # The altitude is the centroid's (the #302 shift moves x/z only).
        assert float(m.group("y")) == pytest.approx(ground, abs=0.001), path


def test_no_relative_building_carries_an_altitude():
    """The bug itself, stated directly: on ground at 40 m and up, no
    RELATIVE_Y building may have a Y anywhere near the ground's altitude."""
    paths, blocks = _emit_one_of_each()
    ys = [float(blocks[p].group("y")) for p in paths if BUILDING_PREFAB_RELATIVE_Y[p]]
    assert len(ys) == 71
    assert max(ys) < 1.0
