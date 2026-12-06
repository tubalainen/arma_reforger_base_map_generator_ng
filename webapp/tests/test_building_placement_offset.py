"""Issue #302: a building's bounding-box centre, not its origin, lands on the footprint.

A prefab's origin is not the centre of its box. CowShed_E_01_long's bounds
run z -45.3 ... +25.2 (Workbench GetBounds, 1.9.0.42), so placing its origin on
the footprint centroid left the shed 10 m off along its length. The layer now
shifts the origin by the box-centre offset, rotated by the entity's yaw.

The check below is independent of the code's rotation. It reads the emitted
``coords`` and ``angles``, then puts the box centre where Workbench would put
it, using the axis vectors measured at yaw 30:

    local +X -> (0.8660, -0.5000)   local +Z -> (0.5000, 0.8660)   (east, north)

and requires that point to be the footprint centroid within 0.5 m. Presence
is asserted first: the buildings are emitted, and the offsets are large.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.buildings import (  # noqa: E402
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    prefab_long_axis,
)

COWSHED_LONG = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et"
)
HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"

_PROBE_YAW = 30.0
_PROBE_X = (0.8660, -0.5000)
_PROBE_Z = (0.5000, 0.8660)


def _axes(yaw_deg):
    t = math.radians(yaw_deg)
    return (math.cos(t), -math.sin(t)), (math.sin(t), math.cos(t))


def test_oracle_matches_the_workbench_measurement():
    x_axis, z_axis = _axes(_PROBE_YAW)
    assert x_axis == pytest.approx(_PROBE_X, abs=1e-3)
    assert z_axis == pytest.approx(_PROBE_Z, abs=1e-3)


def test_the_offsets_are_real():
    """Presence: without a large offset this whole file would pass vacuously."""
    cx, cz = BUILDING_PREFAB_CENTRE_M[COWSHED_LONG]
    assert math.hypot(cx, cz) > 9.0
    cx, cz = BUILDING_PREFAB_CENTRE_M[HALL]
    assert math.hypot(cx, cz) > 5.0
    assert prefab_long_axis(COWSHED_LONG) == "Z"
    assert prefab_long_axis(HALL) == "X"


def test_every_measured_prefab_has_a_centre():
    assert set(BUILDING_PREFAB_CENTRE_M) == set(BUILDING_PREFAB_FOOTPRINT_M)
    for path, (cx, cz) in BUILDING_PREFAB_CENTRE_M.items():
        w, d = BUILDING_PREFAB_FOOTPRINT_M[path]
        # The centre lies inside the box's own half-extents of the origin.
        assert abs(cx) < w / 2 and abs(cz) < d / 2, path


# --- end to end: extractor -> buildings.layer ------------------------------

class _Identity:
    """lon/lat x 1000 -> terrain x (east) / z (north), metres."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 0.0,
                 "z": round(p["y"] * 1000, 3)} for p in points]


_BLOCK_RE = re.compile(
    r'^\w+ : "\{[0-9A-F]{16}\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n'
    r'(?: angles 0 (?P<yaw>-?[\d.]+) 0\n)?\}',
    re.MULTILINE,
)


def _footprint(idx, long_m, short_m, bearing_deg, lon, lat):
    """A rectangle in metres (1 degree = 1000 m, the _Identity scale is not
    used here: the extractor measures in real metres) with its long side at
    ``bearing_deg``."""
    t = math.radians(bearing_deg)
    ex, ny = math.sin(t), math.cos(t)
    px, py = ny, -ex
    m_lon = 111320.0 * math.cos(math.radians(lat))
    corners = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = sl * long_m / 2 * ny + ss * short_m / 2 * py
        corners.append([lon + e / m_lon, lat + n / 110540.0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "properties": {"osm_id": 302000 + idx, "building_type": "yes",
                       "height": 0, "name": ""},
    }


def _emit(features):
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.feature_extractor import extract_building_features

    buildings = extract_building_features(
        {"type": "FeatureCollection", "features": features}, "SE"
    )["buildings"]
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
        },
        road_data={"roads": []},
        transformer=_Identity(),
        elevation_array=None,
        building_data={"buildings": buildings},
    )
    gen._reset_naming_state()
    return buildings, gen._generate_buildings_layer()


@pytest.mark.parametrize("bearing", [23.0, 61.0, 118.0, 157.0])
@pytest.mark.parametrize("path,long_m,short_m", [
    (COWSHED_LONG, 60.3, 18.5),    # Z-long: SE farm barn shape
    (HALL, 46.3, 34.0),            # X-long: FR compact hall shape
])
def test_box_centre_lands_on_the_centroid(path, long_m, short_m, bearing):
    lon, lat = 1.2, 1.4
    buildings, out = _emit([_footprint(1, long_m, short_m, bearing, lon, lat)])
    assert len(buildings) == 1
    assert buildings[0]["enfusion_prefab"] == path

    blocks = [m for m in _BLOCK_RE.finditer(out) if m.group("path") == path]
    assert len(blocks) == 1, out
    m = blocks[0]
    x, z = float(m.group("x")), float(m.group("z"))
    yaw = float(m.group("yaw") or 0.0)
    assert yaw != 0.0

    centroid = buildings[0]["center"]
    cx_world, cz_world = centroid[0] * 1000, centroid[1] * 1000

    lx, lz = BUILDING_PREFAB_CENTRE_M[path]
    x_axis, z_axis = _axes(yaw)
    box_x = x + lx * x_axis[0] + lz * z_axis[0]
    box_z = z + lx * x_axis[1] + lz * z_axis[1]
    assert math.hypot(box_x - cx_world, box_z - cz_world) <= 0.5, (
        (box_x, box_z), (cx_world, cz_world)
    )
    # ...and the origin itself is visibly not on the centroid: the shift is real.
    assert math.hypot(x - cx_world, z - cz_world) > 4.0


def test_unrotated_building_is_shifted_by_the_raw_offset():
    """A north-south cowshed (bearing 0 -> yaw 0, no angles line) is moved
    by exactly its local offset."""
    lon, lat = 2.0, 2.0
    buildings, out = _emit([_footprint(2, 60.3, 18.5, 0.0, lon, lat)])
    assert len(buildings) == 1 and buildings[0]["enfusion_prefab"] == COWSHED_LONG
    blocks = [m for m in _BLOCK_RE.finditer(out) if m.group("path") == COWSHED_LONG]
    assert len(blocks) == 1
    m = blocks[0]
    assert m.group("yaw") is None or float(m.group("yaw")) == pytest.approx(0.0, abs=0.05)
    lx, lz = BUILDING_PREFAB_CENTRE_M[COWSHED_LONG]
    centroid = buildings[0]["center"]
    assert float(m.group("x")) == pytest.approx(centroid[0] * 1000 - lx, abs=0.01)
    assert float(m.group("z")) == pytest.approx(centroid[1] * 1000 - lz, abs=0.01)
