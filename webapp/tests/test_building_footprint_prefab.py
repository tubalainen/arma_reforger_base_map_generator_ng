"""Issue #214: the building prefab follows the footprint size, not the tag alone.

Before the fix every ``building=yes`` became House_Village_E_1I01 whatever its
size: a 12 m² shed and a 642 m² building came out as the same village house.
``footprint_area_m2`` was computed and never read.

The fixtures are real polygons at 59.3°N (the SE_59N_16E reporter map), built
in metres and converted to degrees, so they also cover the cos(latitude)
scaling the size measure depends on. Every test that asserts on a prefab
first asserts that the building was extracted at all, so an empty result
cannot pass vacuously.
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
    BUILDING_SIZE_CLASSES,
    KNOWN_BUILDING_PREFABS,
    building_prefab_reference,
    prefab_footprint_m2,
    select_building_prefab,
)

SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
VILLAGE = (
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et"
)
TOWN = "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et"
# #293: a 25 x 25 m (642 m²) building is above the 435 m² cut and compact,
# so it now gets the factory hall rather than the town house.
HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"

LAT = 59.32
LON = 15.57
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT))


def _rect(idx, width_m, depth_m, building_type="yes", angle_deg=0.0,
          lon=LON, lat=LAT):
    """A ``width_m`` x ``depth_m`` rectangle rotated by ``angle_deg``, as the
    GeoJSON feature the OSM parser hands to extract_building_features."""
    a = math.radians(angle_deg)
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        x = sx * width_m / 2
        y = sy * depth_m / 2
        xr = x * math.cos(a) - y * math.sin(a)
        yr = x * math.sin(a) + y * math.cos(a)
        m_lon = 111320.0 * math.cos(math.radians(lat))
        corners.append([lon + xr / m_lon, lat + yr / M_PER_DEG_LAT])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "properties": {
            "osm_id": 214000 + idx,
            "building_type": building_type,
            "height": 0,
            "name": "",
        },
    }


def _square(idx, area_m2, building_type="yes", lon=LON, lat=LAT):
    side = math.sqrt(area_m2)
    return _rect(idx, side, side, building_type, lon=lon, lat=lat)


def _extract(*features):
    from services.feature_extractor import extract_building_features
    result = extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE"
    )
    return {b["osm_id"]: b for b in result["buildings"]}


# ---------------------------------------------------------------------------
# The reported case
# ---------------------------------------------------------------------------

class TestSameTagDifferentSize:
    """The case from the issue: same tag, 12 m² and 642 m²."""

    def test_both_buildings_are_extracted_with_a_prefab(self):
        got = _extract(_square(1, 12.0), _square(2, 642.0))
        assert set(got) == {214001, 214002}
        for b in got.values():
            assert b["building_type"] == "yes"
            assert b["prefab_category"] == "Building_Generic"
            assert b["enfusion_prefab"], b
        assert got[214001]["footprint_area_m2"] == pytest.approx(12.0, rel=0.02)
        assert got[214002]["footprint_area_m2"] == pytest.approx(642.0, rel=0.02)

    def test_12_and_642_square_metres_get_different_prefabs(self):
        got = _extract(_square(1, 12.0), _square(2, 642.0))
        assert len(got) == 2
        small = got[214001]["enfusion_prefab"]
        large = got[214002]["enfusion_prefab"]
        assert small != large
        assert small == SHED
        assert large == HALL

    def test_a_300_square_metre_building_is_still_the_town_house(self):
        """#293 moved only what is above its 435 m² cut."""
        got = _extract(_square(4, 300.0))
        assert got[214004]["enfusion_prefab"] == TOWN

    def test_a_house_sized_building_stays_the_village_house(self):
        got = _extract(_square(3, 100.0))
        assert got[214003]["enfusion_prefab"] == VILLAGE

    def test_category_stays_tag_derived(self):
        """Only the prefab follows the size; prefab_category is still the
        tag's, so naming and anything else keyed on it is unchanged."""
        got = _extract(_square(1, 12.0), _square(2, 642.0))
        assert {b["prefab_category"] for b in got.values()} == {"Building_Generic"}

    def test_every_chosen_prefab_has_a_verified_guid(self):
        got = _extract(_square(1, 12.0), _square(2, 642.0), _square(3, 100.0))
        assert len(got) == 3
        for b in got.values():
            ref = building_prefab_reference(b["enfusion_prefab"])
            assert ref is not None, b["enfusion_prefab"]
            assert ref[1] == BUILDING_PREFAB_GUIDS[b["enfusion_prefab"]]


# ---------------------------------------------------------------------------
# Size measure
# ---------------------------------------------------------------------------

class TestFootprintMeasure:

    def test_bbox_is_the_oriented_rectangle_in_metres(self):
        """A 4 x 3 m building at 30 degrees has a 12 m² oriented box. Fitting
        the rectangle in raw degrees, or taking the axis-aligned envelope,
        gives a different number at 59°N."""
        got = _extract(_rect(5, 4.0, 3.0, angle_deg=30.0))
        assert 214005 in got
        assert got[214005]["footprint_bbox_m2"] == pytest.approx(12.0, rel=0.02)

    def test_l_shaped_building_is_matched_by_its_box(self):
        """An L of two 8 x 2 m arms has 28 m² of floor, which on its own would
        read as a shed, but spans an 8 x 8 m box: matched box against box (the
        prefab sizes are boxes too) it is a house."""
        d_lon = 1 / M_PER_DEG_LON
        d_lat = 1 / M_PER_DEG_LAT
        pts = [(0, 0), (8, 0), (8, 2), (2, 2), (2, 8), (0, 8), (0, 0)]
        feature = _square(6, 1.0)
        feature["geometry"]["coordinates"] = [
            [[LON + x * d_lon, LAT + y * d_lat] for x, y in pts]
        ]
        got = _extract(feature)
        assert 214006 in got
        assert got[214006]["footprint_area_m2"] == pytest.approx(28.0, rel=0.02)
        assert got[214006]["footprint_bbox_m2"] == pytest.approx(64.0, rel=0.02)
        assert select_building_prefab("Building_Generic", 28.0) == SHED
        assert got[214006]["enfusion_prefab"] == VILLAGE


# ---------------------------------------------------------------------------
# The selector
# ---------------------------------------------------------------------------

class TestSelectBuildingPrefab:

    @pytest.mark.parametrize("size", [0, -5.0, None, float("nan"), "x"])
    def test_unknown_size_keeps_the_category_default(self, size):
        assert select_building_prefab("Building_Generic", size) == VILLAGE
        assert select_building_prefab("Building_Residential", size) == TOWN

    def test_unknown_category_is_still_none(self):
        assert select_building_prefab("Building_Nope", 100.0) is None
        assert select_building_prefab(None, 100.0) is None

    def test_band_edges_are_the_geometric_means_of_the_measured_sizes(self):
        shed, village, town = (prefab_footprint_m2(p) for p in (SHED, VILLAGE, TOWN))
        cut_low = math.sqrt(shed * village)
        cut_high = math.sqrt(village * town)
        assert 30 < cut_low < 40 and 150 < cut_high < 170
        assert select_building_prefab("Building_Generic", cut_low * 0.98) == SHED
        assert select_building_prefab("Building_Generic", cut_low * 1.02) == VILLAGE
        assert select_building_prefab("Building_Generic", cut_high * 0.98) == VILLAGE
        assert select_building_prefab("Building_Generic", cut_high * 1.02) == TOWN

    def test_a_cottage_is_not_a_shed(self):
        """Log ratio, not plain difference: 60 m² is 50 away from the shed and
        64 from the house, but five times the shed and half the house."""
        assert select_building_prefab("Building_Generic", 60.0) == VILLAGE

    @pytest.mark.parametrize("category", ["Building_House", "Building_Residential"])
    def test_a_tagged_house_never_becomes_a_shed(self, category):
        assert select_building_prefab(category, 12.0) == VILLAGE
        assert select_building_prefab(category, 642.0) == TOWN

    @pytest.mark.parametrize(
        "category",
        sorted(set(KNOWN_BUILDING_PREFABS) - set(BUILDING_SIZE_CLASSES)),
    )
    @pytest.mark.parametrize("size", [5.0, 120.0, 3000.0])
    def test_single_prefab_categories_ignore_size(self, category, size):
        """An explicit tag wins: building=shed stays a shed at 642 m²,
        building=church stays a church at 12 m²."""
        assert select_building_prefab(category, size) == KNOWN_BUILDING_PREFABS[category]

    def test_tagged_shed_and_church_through_the_extractor(self):
        got = _extract(
            _square(7, 642.0, building_type="shed"),
            _square(8, 400.0, building_type="church"),
            _square(9, 12.0, building_type="church"),
        )
        assert set(got) == {214007, 214008, 214009}
        assert got[214007]["enfusion_prefab"] == SHED
        assert got[214008]["enfusion_prefab"] == KNOWN_BUILDING_PREFABS["Building_Church"]
        # #388, owner's decision 2026-12-12: a church under half its
        # prefab's box is sized like building=yes (a 12 m² box: the shed).
        # The selector itself still keeps the tag's prefab (test above).
        assert got[214009]["enfusion_prefab"] == SHED


# ---------------------------------------------------------------------------
# Catalogue invariants
# ---------------------------------------------------------------------------

class TestFootprintCatalogue:

    def test_every_catalogued_prefab_is_measured(self):
        assert set(BUILDING_PREFAB_FOOTPRINT_M) == set(BUILDING_PREFAB_GUIDS)

    def test_measurements_are_plausible_building_sizes(self):
        for path, (w, d) in BUILDING_PREFAB_FOOTPRINT_M.items():
            assert 1.0 < w < 100.0 and 1.0 < d < 100.0, path

    def test_size_classes_are_ordered_and_contain_their_default(self):
        assert BUILDING_SIZE_CLASSES, "no size classes: the #214 fix is inert"
        for category, ladder in BUILDING_SIZE_CLASSES.items():
            assert len(ladder) >= 2, category
            assert KNOWN_BUILDING_PREFABS[category] in ladder
            sizes = [prefab_footprint_m2(p) for p in ladder]
            assert sizes == sorted(sizes), category
            for path in ladder:
                assert building_prefab_reference(path) is not None, path


# ---------------------------------------------------------------------------
# End to end: extractor -> buildings.layer
# ---------------------------------------------------------------------------

class _IdentityTransformer:
    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def test_layer_emits_the_size_matched_prefabs():
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.feature_extractor import extract_building_features

    features = [
        _square(1, 12.0, lon=1.0, lat=1.0),
        _square(2, 642.0, lon=1.5, lat=1.5),
    ]
    buildings = extract_building_features(
        {"type": "FeatureCollection", "features": features}, "SE"
    )["buildings"]
    assert len(buildings) == 2

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
            "elevation": {
                "min_elevation_m": 0, "max_elevation_m": 100,
                "height_scale": 0.03125, "height_offset": 0,
            },
            "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
        },
        road_data={"roads": []},
        transformer=_IdentityTransformer(),
        elevation_array=None,
        building_data={"buildings": buildings},
    )
    gen._reset_naming_state()
    out = gen._generate_buildings_layer()

    for path in (SHED, HALL):
        ref = f'SCR_DestructibleBuildingEntity : "{{{BUILDING_PREFAB_GUIDS[path]}}}{path}"'
        assert ref in out, f"{ref!r} missing from:\n{out}"
    assert f"{{{BUILDING_PREFAB_GUIDS[VILLAGE]}}}" not in out
