"""Issue #294: building yaw is taken in metres and honours each prefab's long axis.

Two bugs, both checked against what Workbench does rather than against the
code's own formula:

1. The angle was ``atan2`` on raw lon/lat degrees. At 59.3 N a degree of
   longitude is ~0.51 of a degree of latitude, so every diagonal wall came
   out at the wrong angle.
2. The angle was the *maths* angle (anticlockwise from east) and was written
   as the yaw, the same for every prefab. Enfusion's yaw is a compass bearing
   of the prefab's local +Z, and the catalogued prefabs are long along
   different local axes (Shed_01 along X, the village house along Z).

The orientation oracle below is the Workbench measurement itself (Tools and
game 1.9.0.42, a prefab created with ``angles "0 30 0"``):

    local +X -> (0.8660, 0, -0.5000)
    local +Z -> (0.5000, 0,  0.8660)

with terrain x = east, z = north. ``_axes`` is the rotation that reproduces
those vectors, and a test pins it to them, so the oracle cannot drift
towards whatever the code does.

Footprints are built in metres at a bearing that is not a multiple of 45
degrees (the old and new angle coincide there) and converted to degrees at
59.3 N. Every test asserts the building was extracted before asserting on it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.buildings import (  # noqa: E402
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_GUIDS,
    building_yaw_deg,
    prefab_long_axis,
)

SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
VILLAGE = (
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et"
)

LAT = 59.32
LON = 15.57
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT))

# Workbench, yaw 30: where the prefab's local axes point, as (east, north).
_PROBE_YAW = 30.0
_PROBE_X = (0.8660, -0.5000)
_PROBE_Z = (0.5000, 0.8660)


def _axes(yaw_deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """World (east, north) direction of a prefab's local +X and +Z at a yaw."""
    t = math.radians(yaw_deg)
    return (math.cos(t), -math.sin(t)), (math.sin(t), math.cos(t))


def _bearing_vector(bearing_deg: float) -> tuple[float, float]:
    t = math.radians(bearing_deg)
    return math.sin(t), math.cos(t)


def _parallel(u, v, tol_deg=0.5) -> bool:
    cross = abs(u[0] * v[1] - u[1] * v[0])
    return cross <= math.sin(math.radians(tol_deg))


def _footprint(idx, long_m, short_m, bearing_deg, building_type="yes",
               lon=LON, lat=LAT):
    """A long_m x short_m rectangle whose long side has ``bearing_deg``."""
    ex, ny = _bearing_vector(bearing_deg)       # along the long side
    px, py = ny, -ex                             # across it
    m_lon = 111320.0 * math.cos(math.radians(lat))
    corners = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = sl * long_m / 2 * ny + ss * short_m / 2 * py
        corners.append([lon + e / m_lon, lat + n / M_PER_DEG_LAT])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "properties": {
            "osm_id": 294000 + idx, "building_type": building_type,
            "height": 0, "name": "",
        },
    }


def _extract(*features):
    from services.feature_extractor import extract_building_features
    result = extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE"
    )
    return {b["osm_id"]: b for b in result["buildings"]}


def _long_axis_world(path: str, yaw: float) -> tuple[float, float]:
    """Where the prefab's longer side points after Workbench applies ``yaw``,
    using the measured width (X) and depth (Z) to know which axis that is."""
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[path]
    x_axis, z_axis = _axes(yaw)
    return x_axis if width > depth else z_axis


class TestOracle:

    def test_axes_reproduce_the_workbench_measurement(self):
        x_axis, z_axis = _axes(_PROBE_YAW)
        assert x_axis == pytest.approx(_PROBE_X, abs=1e-3)
        assert z_axis == pytest.approx(_PROBE_Z, abs=1e-3)

    def test_the_two_test_prefabs_have_different_long_axes(self):
        """Presence first: the parallel tests are only meaningful if one
        prefab is X-long and the other Z-long."""
        w, d = BUILDING_PREFAB_FOOTPRINT_M[SHED]
        assert w > d and prefab_long_axis(SHED) == "X"
        w, d = BUILDING_PREFAB_FOOTPRINT_M[VILLAGE]
        assert d > w and prefab_long_axis(VILLAGE) == "Z"


class TestBearingInMetres:

    @pytest.mark.parametrize("bearing", [30.0, 60.0, 117.0, 160.0])
    def test_footprint_bearing_is_the_one_built(self, bearing):
        got = _extract(_footprint(1, 14.0, 9.0, bearing))
        assert 294001 in got
        assert got[294001]["footprint_bearing_deg"] == pytest.approx(bearing, abs=0.2)
        assert got[294001]["footprint_box_m"] == pytest.approx([14.0, 9.0], rel=0.01)

    def test_the_old_degree_angle_is_skewed_at_59n(self):
        """The pre-#294 computation on the same footprint, reproduced here,
        is far from the true direction: the skew this issue fixes."""
        bearing = 60.0
        feature = _footprint(2, 14.0, 9.0, bearing)
        coords = feature["geometry"]["coordinates"][0]
        best, best_len = 0.0, 0.0
        for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            if length > best_len:
                best_len, best = length, math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360
        true_maths_angle = (90.0 - bearing) % 180.0          # 30 degrees
        old = best % 180.0
        assert abs(old - true_maths_angle) > 10.0, old
        got = _extract(feature)
        assert got[294002]["footprint_bearing_deg"] == pytest.approx(bearing, abs=0.2)


class TestYawLaysTheLongSideAlongTheFootprint:

    @pytest.mark.parametrize("bearing", [30.0, 60.0, 117.0, 160.0])
    def test_x_long_and_z_long_prefabs_on_the_same_bearing(self, bearing):
        # 5.2 x 2.3 m (12 m²) becomes Shed_01; 14 x 9 m (126 m²) the village house.
        got = _extract(
            _footprint(10, 5.2, 2.3, bearing),
            _footprint(11, 14.0, 9.0, bearing),
        )
        assert set(got) == {294010, 294011}
        shed, house = got[294010], got[294011]
        assert shed["enfusion_prefab"] == SHED
        assert house["enfusion_prefab"] == VILLAGE

        footprint_dir = _bearing_vector(bearing)
        assert _parallel(_long_axis_world(SHED, shed["rotation_deg"]), footprint_dir)
        assert _parallel(_long_axis_world(VILLAGE, house["rotation_deg"]), footprint_dir)
        # Same footprint direction, different long axes: a quarter turn apart.
        diff = (shed["rotation_deg"] - house["rotation_deg"]) % 180.0
        assert diff == pytest.approx(90.0, abs=0.1)

    @pytest.mark.parametrize("path", sorted(BUILDING_PREFAB_FOOTPRINT_M))
    def test_every_measured_prefab(self, path):
        for bearing in (0.0, 22.5, 75.0, 133.0):
            yaw = building_yaw_deg(path, bearing)
            assert 0.0 <= yaw < 180.0
            assert _parallel(_long_axis_world(path, yaw), _bearing_vector(bearing)), (
                path, bearing, yaw,
            )

    def test_layer_writes_the_yaw(self):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        class _Identity:
            def transform_points(self, points, elevation_array=None):
                return [{"x": round(p["x"] * 1000, 3), "y": 0.0,
                         "z": round(p["y"] * 1000, 3)} for p in points]

        buildings = list(_extract(
            _footprint(20, 14.0, 9.0, 60.0, lon=1.0, lat=1.0),
        ).values())
        assert len(buildings) == 1 and buildings[0]["enfusion_prefab"] == VILLAGE
        yaw = buildings[0]["rotation_deg"]
        assert yaw == pytest.approx(60.0, abs=0.2)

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
        out = gen._generate_buildings_layer()
        assert f"{{{BUILDING_PREFAB_GUIDS[VILLAGE]}}}" in out
        assert f" angles 0 {yaw:.2f} 0" in out


def test_unknown_size_keeps_yaw_zero():
    """A footprint that cannot be measured gets no rotation rather than a
    guessed one."""
    from services.feature_extractor import extract_building_features
    feature = _footprint(30, 14.0, 9.0, 60.0)
    feature["geometry"]["coordinates"] = [[[LON, LAT], [LON, LAT], [LON, LAT], [LON, LAT]]]
    result = extract_building_features(
        {"type": "FeatureCollection", "features": [feature]}, "SE"
    )["buildings"]
    assert len(result) == 1
    assert result[0]["rotation_deg"] == 0.0
