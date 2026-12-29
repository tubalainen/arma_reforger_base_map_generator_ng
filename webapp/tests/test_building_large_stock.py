"""Issue #293: large ``building=yes`` get a barn or hall, not a 207 m² town house.

After #214 the largest prefab a generic building could get was
House_Town_E_2I01 (12.4 x 16.8 m), so a 77 x 50 m farm building became a
town house. The fixtures are the real large boxes from the SE_59N_16E farm
map and the Reforger19Check FR map (long side x short side, metres), built at
59.3 N at a bearing that is not a multiple of 45 degrees. Presence is asserted
before any prefab.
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
    BUILDING_HALL_STOCK,
    BUILDING_LARGE_STOCK,
    BUILDING_PREFAB_CLASS,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_GUIDS,
    BUILDING_SIZE_CLASSES,
    KNOWN_BUILDING_PREFABS,
    building_prefab_reference,
    prefab_footprint_m2,
    prefab_long_axis,
    select_building_prefab,
)

SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
VILLAGE = (
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et"
)
TOWN = "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et"
COWSHED_SHORT = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_short.et"
)
COWSHED_LONG = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et"
)
HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
LARGE = {COWSHED_SHORT, COWSHED_LONG, HALL}

LAT = 59.32
LON = 15.57
BEARING = 23.0


def _footprint(idx, long_m, short_m, building_type="yes", bearing=BEARING,
               lon=LON, lat=LAT):
    t = math.radians(bearing)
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
        "properties": {"osm_id": 293000 + idx, "building_type": building_type,
                       "height": 0, "name": ""},
    }


def _extract(*features):
    from services.feature_extractor import extract_building_features
    result = extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE"
    )
    return {b["osm_id"]: b for b in result["buildings"]}


class TestRealLargeBuildings:

    # (long, short) of real boxes, and the prefab they should get.
    CASES = [
        (1, 52.7, 16.3, COWSHED_SHORT),   # SE, 860 m², long barn
        (2, 60.3, 18.5, COWSHED_LONG),    # SE, 1112 m², long barn
        (3, 95.3, 21.4, COWSHED_LONG),    # FR, 2035 m², ratio 4.5
        (4, 46.3, 34.0, HALL),            # FR, 1574 m², ratio 1.4
        (5, 32.6, 27.0, HALL),            # FR, 882 m², ratio 1.2
        (6, 51.2, 9.1, COWSHED_SHORT),    # FR, 467 m², ratio 5.6
    ]

    def test_all_are_extracted_as_generic_buildings(self):
        got = _extract(*(_footprint(i, a, b) for i, a, b, _ in self.CASES))
        assert set(got) == {293000 + i for i, *_ in self.CASES}
        for i, a, b, _ in self.CASES:
            building = got[293000 + i]
            assert building["prefab_category"] == "Building_Generic"
            assert building["footprint_box_m"] == pytest.approx([a, b], rel=0.01)

    @pytest.mark.parametrize("idx,long_m,short_m,expected", CASES)
    def test_gets_the_large_prefab_closest_in_shape(self, idx, long_m, short_m, expected):
        got = _extract(_footprint(idx, long_m, short_m))
        assert 293000 + idx in got
        prefab = got[293000 + idx]["enfusion_prefab"]
        assert prefab != TOWN
        assert prefab == expected

    def test_the_3835_square_metre_farm_building_is_not_a_town_house(self):
        got = _extract(_footprint(7, 77.3, 49.6))
        assert 293007 in got
        assert got[293007]["enfusion_prefab"] in LARGE

    def test_long_and_compact_of_similar_area_differ(self):
        """The point of matching by shape: area alone cannot tell a 900 m²
        barn from a 900 m² hall."""
        got = _extract(_footprint(8, 55.0, 16.4), _footprint(9, 30.0, 30.0))
        assert set(got) == {293008, 293009}
        assert got[293008]["footprint_bbox_m2"] == pytest.approx(902.0, rel=0.01)
        assert got[293009]["footprint_bbox_m2"] == pytest.approx(900.0, rel=0.01)
        assert got[293008]["enfusion_prefab"] == COWSHED_SHORT
        assert got[293009]["enfusion_prefab"] == HALL


class TestCut:

    def test_cut_is_between_the_town_house_and_the_smallest_large_prefab(self):
        cut = math.sqrt(prefab_footprint_m2(TOWN) * prefab_footprint_m2(COWSHED_SHORT))
        assert 430 < cut < 440
        assert select_building_prefab("Building_Generic", cut * 0.99) == TOWN
        assert select_building_prefab("Building_Generic", cut * 1.01) in LARGE

    @pytest.mark.parametrize("area", [5.0, 12.0, 30.0, 40.0, 100.0, 159.0, 161.0, 300.0, 430.0])
    def test_released_bands_below_the_cut_are_unchanged(self, area):
        """The #214 ladder, recomputed independently, still decides below 435 m²."""
        released = min(
            (SHED, VILLAGE, TOWN),
            key=lambda p: abs(math.log(area / prefab_footprint_m2(p))),
        )
        side = math.sqrt(area)
        assert select_building_prefab("Building_Generic", area, (side, side)) == released

    def test_unknown_sides_fall_back_to_area(self):
        assert select_building_prefab("Building_Generic", 950.0) == COWSHED_SHORT
        assert select_building_prefab("Building_Generic", 950.0, (0.0, 0.0)) == COWSHED_SHORT
        assert select_building_prefab("Building_Generic", 1400.0, None) == COWSHED_LONG

    def test_unknown_size_still_keeps_the_default(self):
        assert select_building_prefab("Building_Generic", 0, (50.0, 20.0)) == VILLAGE


class TestOnlyGenericBuildings:

    @pytest.mark.parametrize("building_type,expected", [
        ("house", TOWN),                                  # house ladder has no large stock
        # #880: a large barn is a cowshed, a large works a closed hall.
        ("barn", COWSHED_SHORT),
        ("industrial", BUILDING_HALL_STOCK[1]),
    ])
    def test_tagged_large_buildings_keep_their_category(self, building_type, expected):
        got = _extract(_footprint(20, 60.3, 18.5, building_type=building_type))
        assert 293020 in got
        assert got[293020]["enfusion_prefab"] == expected

    def test_large_stock_tops_only_the_generic_ladder(self):
        # #397: Lantmäteriet's outbuildings top their ladder with the same
        # large stock; a tagged house, barn or church still does not get it.
        # #564 the service stock; plan 5 C (#572): military buildings top theirs
        # with their own stock.
        assert set(BUILDING_LARGE_STOCK) == {"Building_Generic", "Building_Outbuilding",
                                             "Building_Service", "Building_Military"}
        assert not set(BUILDING_LARGE_STOCK["Building_Military"]) & set(
            BUILDING_LARGE_STOCK["Building_Generic"])

    def test_a_large_church_is_the_large_church_not_the_large_stock(self):
        # #564: the church ladder tops out at Church_01, never a cowshed.
        got = _extract(_footprint(20, 60.3, 18.5, building_type="church"))
        assert "/Church_01/" in got[293020]["enfusion_prefab"]


class TestLargeStockCatalogue:

    def test_group_is_populated(self):
        assert set(BUILDING_LARGE_STOCK["Building_Generic"]) == LARGE

    @pytest.mark.parametrize("path", sorted(LARGE))
    def test_member_is_verified_measured_and_has_an_axis(self, path):
        assert path.startswith("Prefabs/Structures/")
        assert building_prefab_reference(path) == (
            "SCR_DestructibleBuildingEntity", BUILDING_PREFAB_GUIDS[path]
        )
        assert BUILDING_PREFAB_CLASS[path] == "SCR_DestructibleBuildingEntity"
        w, d = BUILDING_PREFAB_FOOTPRINT_M[path]
        assert prefab_footprint_m2(path) > 2 * prefab_footprint_m2(TOWN)
        assert prefab_long_axis(path) == ("X" if w > d else "Z")

    def test_large_stock_is_not_a_category_default(self):
        assert not LARGE & set(KNOWN_BUILDING_PREFABS.values())
        for category, ladder in BUILDING_SIZE_CLASSES.items():
            if category != "Building_Barn":  # #880: a large barn is a cowshed
                assert not LARGE & set(ladder), category

    def test_snapshot_carries_the_large_stock(self):
        from tests.vanilla_resources import collect_config_references, load_snapshot
        refs = collect_config_references()
        resources = load_snapshot()["resources"]
        for path in LARGE:
            assert refs[path] == BUILDING_PREFAB_GUIDS[path]
            assert resources[path] == BUILDING_PREFAB_GUIDS[path]


def test_layer_emits_a_cowshed_along_the_footprint():
    from services.enfusion_project_generator import EnfusionProjectGenerator

    class _Identity:
        def transform_points(self, points, elevation_array=None):
            return [{"x": round(p["x"] * 1000, 3), "y": 0.0,
                     "z": round(p["y"] * 1000, 3)} for p in points]

    buildings = list(_extract(
        _footprint(30, 60.3, 18.5, bearing=BEARING, lon=1.0, lat=1.0)
    ).values())
    assert len(buildings) == 1
    assert buildings[0]["enfusion_prefab"] == COWSHED_LONG
    # The cowshed is long along its local Z, so its yaw is the bearing.
    assert prefab_long_axis(COWSHED_LONG) == "Z"
    assert buildings[0]["rotation_deg"] == pytest.approx(BEARING, abs=0.2)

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
    ref = (f'SCR_DestructibleBuildingEntity : '
           f'"{{{BUILDING_PREFAB_GUIDS[COWSHED_LONG]}}}{COWSHED_LONG}"')
    assert ref in out
    assert f" angles 0 {buildings[0]['rotation_deg']:.2f} 0" in out
