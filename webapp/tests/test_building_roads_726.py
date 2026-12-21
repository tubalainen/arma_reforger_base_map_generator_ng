"""#726: a building whose prefab's box stands on a built road gives way to it.

The case: an outbuilding mapped 26.5 x 10.5 m gets the object pack's barn
(Hayloft_E_01, 24.9 x 18.7 m), whose box reaches 4 m past each long wall; a
service way runs 1.3 m from the west wall (SW_023 on SE_59N_15E).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.building_overlap import placed_box  # noqa: E402
from services.building_roads import skip_buildings_on_roads  # noqa: E402
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.feature_extractor import extract_building_features  # noqa: E402
from services.heightmap_generator import _skip_buildings_on_roads_step  # noqa: E402

LAT0, LON0 = 61.110, 10.452
BBOX = {"south": LAT0, "north": LAT0 + 0.009, "west": LON0, "east": LON0 + 0.018}
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))

# The barn's footprint: x 300..310.5, y 300..326.5 (metres from the corner).
WALL_W, WALL_E = 300.0, 310.5


def _ll(px, py):
    return [LON0 + px / M_PER_DEG_LON, LAT0 + py / M_PER_DEG_LAT]


def _transformer() -> CoordinateTransformer:
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:25833")
    tr.set_terrain_size((1024.0, 1024.0))
    return tr


def _barn(osm_id=1, x=WALL_W, y=300.0, w=10.5, d=26.5, building_type="outbuilding"):
    ring = [_ll(x, y), _ll(x + w, y), _ll(x + w, y + d), _ll(x, y + d), _ll(x, y)]
    feature = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"osm_id": osm_id, "building_type": building_type, "height": 0, "name": ""},
    }
    out = extract_building_features(
        {"type": "FeatureCollection", "features": [feature]}, "SE", object_pack="sfp_objects",
    )["buildings"]
    assert len(out) == 1
    return out[0]


def _road(x0, y0, x1, y1, **props):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [_ll(x0, y0), _ll(x1, y1)]},
        "properties": {"highway": "service", "built_width_m": 4.5, **props},
    }


def _roads(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def test_the_case_gets_the_wide_barn():
    """Guard: the footprint gets the 18.7 m wide barn, whose box reaches
    past the west wall far enough to cover a way 1.3 m from it."""
    barn = _barn()
    assert barn["enfusion_prefab"].endswith("Hayloft_E_01_wood_red.et")
    tr = _transformer()
    box = placed_box(barn, tr)
    west_m, _ = tr.wgs84_to_local(*_ll(WALL_W, 313.0))   # the west wall in terrain metres
    assert min(p[0] for p in box.exterior.coords) < west_m - 3.0


def test_a_barn_whose_box_covers_a_road_beside_it_gives_way():
    buildings = [_barn()]
    stats = skip_buildings_on_roads(
        buildings, _roads(_road(WALL_W - 1.3, 280.0, WALL_W - 1.3, 350.0)), _transformer(),
    )
    assert buildings == []
    assert stats["dropped"] == 1
    assert stats["dropped_by_type"] == {"outbuilding": 1}
    assert stats["dropped_by_prefab"] == {"Hayloft_E_01_wood_red.et": 1}


def test_a_road_clear_of_the_box_keeps_the_barn():
    buildings = [_barn()]
    stats = skip_buildings_on_roads(
        buildings, _roads(_road(WALL_W - 12.0, 280.0, WALL_W - 12.0, 350.0)), _transformer(),
    )
    assert len(buildings) == 1 and stats["dropped"] == 0


def test_a_road_through_the_mapped_footprint_keeps_the_building():
    """The map puts the building there (a passage, a way drawn over it):
    only a box the prefab made larger than the footprint gives way."""
    buildings = [_barn()]
    stats = skip_buildings_on_roads(
        buildings, _roads(_road(305.0, 280.0, 305.0, 350.0)), _transformer(),
    )
    assert len(buildings) == 1 and stats["dropped"] == 0


@pytest.mark.parametrize("props", [{"bridge": "yes"}, {"tunnel": "yes"}])
def test_a_bridge_or_tunnel_is_not_a_road_on_the_ground(props):
    buildings = [_barn()]
    stats = skip_buildings_on_roads(
        buildings, _roads(_road(WALL_W - 1.3, 280.0, WALL_W - 1.3, 350.0, **props)), _transformer(),
    )
    assert len(buildings) == 1 and stats["dropped"] == 0


def test_only_the_building_on_the_road_goes():
    on_road, clear = _barn(osm_id=1), _barn(osm_id=2, x=500.0)
    buildings = [on_road, clear]
    skip_buildings_on_roads(
        buildings, _roads(_road(WALL_W - 1.3, 280.0, WALL_W - 1.3, 350.0)), _transformer(),
    )
    assert [b["osm_id"] for b in buildings] == [2]


def test_the_step_records_the_counts_and_only_runs_on_the_warped_terrain():
    from services.heightmap_generator import project_features_to_terrain

    roads = project_features_to_terrain(
        _roads(_road(WALL_W - 1.3, 280.0, WALL_W - 1.3, 350.0)), _transformer())
    features = {"buildings": [_barn()], "stats": {"total": 1}}
    assert _skip_buildings_on_roads_step(features, roads, _transformer(), {}, None) is None
    assert len(features["buildings"]) == 1
    stats = _skip_buildings_on_roads_step(
        features, roads, _transformer(), {"warped_to_terrain": True}, None,
    )
    assert stats["dropped"] == 1
    assert features["buildings"] == []
    assert features["stats"]["on_roads"] is stats
    assert features["stats"]["total"] == 0


def test_without_roads_the_step_does_not_run():
    features = {"buildings": [_barn()], "stats": {}}
    assert _skip_buildings_on_roads_step(
        features, None, _transformer(), {"warped_to_terrain": True}, None,
    ) is None
    assert len(features["buildings"]) == 1


def test_a_road_that_clips_the_footprint_and_runs_on_in_the_box_gives_way():
    """SW_023: the way cuts a corner of the mapped footprint (5.7 m of it) and
    runs on inside the barn's box (26.6 m): what the prefab adds counts."""
    buildings = [_barn()]
    stats = skip_buildings_on_roads(
        buildings, _roads(_road(WALL_W + 2.0, 296.0, WALL_W - 2.0, 336.0)), _transformer(),
    )
    assert buildings == [] and stats["dropped"] == 1


def test_a_box_corner_over_a_road_is_left_to_the_pads():
    """A road that only clips a corner of the box (less than
    BUILDING_ROAD_GIVE_WAY_M of it inside) keeps the building."""
    from config.buildings import BUILDING_ROAD_GIVE_WAY_M

    tr = _transformer()
    barn = _barn()
    box = placed_box(barn, tr)
    x0, z0 = box.exterior.coords[0][:2]   # a corner of the box, in terrain metres
    lon_a, lat_a = tr.local_to_wgs84(x0 - 3.0, z0 + 0.5)
    lon_b, lat_b = tr.local_to_wgs84(x0 + 0.5, z0 - 3.0)
    road = {"type": "Feature", "geometry": {"type": "LineString",
            "coordinates": [[lon_a, lat_a], [lon_b, lat_b]]}, "properties": {"highway": "service"}}
    from shapely.geometry import LineString
    inside = LineString([(x0 - 3.0, z0 + 0.5), (x0 + 0.5, z0 - 3.0)]).intersection(box).length
    assert 0.0 < inside < BUILDING_ROAD_GIVE_WAY_M
    buildings = [barn]
    assert skip_buildings_on_roads(buildings, _roads(road), tr)["dropped"] == 0
    assert len(buildings) == 1


def test_roads_in_the_terrain_crs_are_read_as_generate_heightmap_holds_them():
    """generate_heightmap holds the roads projected (project_features_to_terrain)."""
    from services.heightmap_generator import project_features_to_terrain

    tr = _transformer()
    projected = project_features_to_terrain(
        _roads(_road(WALL_W - 1.3, 280.0, WALL_W - 1.3, 350.0)), tr)
    buildings = [_barn()]
    assert skip_buildings_on_roads(buildings, projected, tr, projected=True)["dropped"] == 1
    # The same features read as WGS84 are nowhere near the barn.
    buildings = [_barn()]
    assert skip_buildings_on_roads(buildings, projected, tr)["dropped"] == 0


@pytest.mark.parametrize("building_type", ["apartments", "commercial", "house", "public", "school"])
def test_a_town_building_at_the_street_edge_is_kept(building_type):
    """Gamla stan: houses and shops stand at the street's edge and their
    prefabs reach over it (66 of 246 dropped there before). They do not give
    way; only the farm, outbuilding and industrial categories do."""
    from config.buildings import BUILDING_ROAD_GIVE_WAY_CATEGORIES

    tr = _transformer()
    street = _roads(_road(WALL_W - 0.3, 280.0, WALL_W - 0.3, 350.0, highway="residential"))
    town = _barn(w=9.0, d=24.0, building_type=building_type)
    assert town["prefab_category"] not in BUILDING_ROAD_GIVE_WAY_CATEGORIES
    # Guard: the same building in any category would give way here.
    probe = [dict(town)]
    stats = skip_buildings_on_roads(probe, street, tr,
                                    categories=frozenset({town["prefab_category"]}))
    assert stats["dropped"] == 1
    buildings = [town]
    assert skip_buildings_on_roads(buildings, street, tr)["dropped"] == 0
    assert len(buildings) == 1
