"""#766: what the Workbench check of the first test map found. Petrol stations
and bus stops stand on ground levelled for them, on asphalt and clear of
bushes, and no garden fence runs in front of a garage or a terrace's doors."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from config import scandi_landmarks as SL, scandi_objects as SO
from config.object_packs import SCANDI_OBJECTS, SFP_OBJECTS
from services.building_pads import PlacedBuilding
from services.forest_planter import TerrainHeights
from services.landmarks import footprint, landmark_entities
from services.prepared_ground import prepare_ground, prepare_ground_step
from tests.test_scandi_landmarks_766 import _spot

PACKS = (SCANDI_OBJECTS.key, SFP_OBJECTS.key)
CELL, N = 2.0, 201
SIZE = (N - 1) * CELL
ROAD_Z, HALF = 200.0, 3.0


class _Local:
    """lon/lat are the terrain metres themselves."""

    terrain_size_m = (SIZE, SIZE)

    def transform_points(self, points, elevation_array=None):
        return [{"x": p["x"], "y": 0.0, "z": p["y"]} for p in points]

    def wgs84_to_local_arrays(self, xs, ys):
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _road(z=ROAD_Z, highway="secondary", x0=0.0, x1=SIZE):
    return {"type": "Feature", "properties": {"highway": highway, "built_width_m": 2 * HALF},
            "geometry": {"type": "LineString", "coordinates": [[x0, z], [x1, z]]}}


def _object(kind, x, z, osm_id=1, **props):
    own = ({"highway": "bus_stop", "kind": "bus_stop", "shelter": "yes"} if kind == "bus_stop"
           else {"street_object": kind, "kind": kind})
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, z]},
            "properties": {"osm_id": osm_id, "osm_type": "node", "name": "", **own, **props}}


def _terrain(ditch=1.2):
    """A road with a ditch on both sides, on ground that falls 1 % east."""
    x, z = np.meshgrid(np.arange(N) * CELL, (N - 1 - np.arange(N)) * CELL)
    away = np.abs(z - ROAD_Z)
    cut = np.clip(1.0 - np.abs(away - (HALF + 3.0)) / 3.0, 0.0, 1.0) * ditch
    return 50.0 - 0.01 * x - np.where(away > HALF + 1.0, cut, 0.0), away <= HALF + 1.0


def _prepare(*objects, roads=None, terrain=None, packs=PACKS, wet=None, buildings=()):
    ground, keep = terrain or _terrain()
    natural = ground.copy()
    roads = {"features": [_road()] if roads is None else roads}
    out, prepared = prepare_ground(
        ground, {"features": list(objects)}, list(buildings), _Local(), CELL, roads, packs, "SE",
        keep.copy(), wet)
    return natural, out, keep, prepared


def _under(ground, shape):
    """The ground's heights over the whole of ``shape``."""
    x0, z0, x1, z1 = shape.bounds
    xs, zs = (g.ravel() for g in np.meshgrid(np.linspace(x0, x1, 60), np.linspace(z0, z1, 60)))
    inside = np.array([shape.contains(Point(p)) for p in zip(xs, zs)])
    return TerrainHeights(ground, CELL).at(xs[inside], zs[inside])


@pytest.mark.parametrize("kind, z", [("bus_stop", 206.0), ("fuel", 240.0), ("fuel_sign", 215.0)])
def test_the_ground_under_it_is_level_where_it_was_not(kind, z):
    natural, out, keep, prepared = _prepare(_object(kind, 200.0, z))
    ((key, group),) = prepared.groups.items()
    assert key == (kind, "node", 1)
    shape = footprint(group[0])
    assert np.ptp(_under(natural, shape)) > 0.15
    assert np.ptp(_under(out, shape)) < 0.05
    assert (out[keep] == natural[keep]).all()                    # the road is as it was
    far = np.hypot(*(np.indices(out.shape) - np.array([[[N - 1 - z / CELL]], [[100.0]]]))) > 35
    assert (out[far] == natural[far]).all()


def test_a_shelter_and_a_sign_are_level_with_the_road():
    _, out, _, prepared = _prepare(_object("bus_stop", 200.0, 206.0), _object("fuel_sign", 100.0, 215.0, 2))
    for group in prepared.groups.values():
        spot = group[0]
        assert _under(out, footprint(spot)).mean() == pytest.approx(50.0 - 0.01 * spot.x, abs=0.05)
    shelter = prepared.groups["bus_stop", "node", 1]
    assert [s.prefab for s in shelter] == [SL.SHELTER_COUNTRY, SL.STOP_SIGN]
    (entity, _) = landmark_entities(shelter, TerrainHeights(out, CELL))
    assert (_under(out, footprint(shelter[0])) - entity["coords"][1]).max() < 0.01


def test_a_shelter_on_a_slope_has_no_ground_above_its_floor():
    class Slope:
        def at(self, xs, zs):
            return np.asarray(zs, dtype=float) * 0.1

    spot = _spot("bus_stop", 100.0, 100.0, prefab=SL.SHELTER_COUNTRY, shelter=True)
    (entity,) = landmark_entities([spot], Slope())
    top = max(z for _, z in footprint(spot).exterior.coords) * 0.1
    assert entity["coords"][1] == pytest.approx(top, abs=1e-6)


def test_a_station_has_a_drive_over_the_ditch():
    natural, out, _, prepared = _prepare(_object("fuel", 200.0, 240.0))
    apron = prepared.aprons["fuel", "node", 1]
    station = footprint(prepared.groups["fuel", "node", 1][0])
    assert apron.contains(station) and apron.distance(LineString([(150, ROAD_Z), (250, ROAD_Z)])) == 0
    middle = LineString([(200.0, ROAD_Z), (200.0, station.bounds[1])])
    heights = [TerrainHeights(out, CELL).at(*(np.array([v]) for v in middle.interpolate(d).coords[0]))[0]
               for d in np.arange(0.0, middle.length, 1.0)]
    assert np.abs(np.diff(heights)).max() < 0.15                  # was 0.4 m a metre
    assert np.ptp([TerrainHeights(natural, CELL).at(np.array([200.0]), np.array([z]))[0]
                   for z in (201.0, 206.0)]) > 1.0


def test_a_mapped_service_road_is_the_drive():
    service = _road(225.0, "service", 150.0, 260.0)
    _, _, _, prepared = _prepare(_object("fuel_canopy", 200.0, 232.0, axis_deg=90.0),
                                 roads=[_road(), service])
    apron = prepared.aprons["fuel_canopy", "node", 1]
    assert apron.bounds[1] > ROAD_Z + 10


def test_canopy_and_shop_share_level_paved_ground(monkeypatch):
    import services.building_pads as pads

    place = PlacedBuilding(SO.FUEL_SHOP, 200.0, 262.0, 0.0, 0.0)
    monkeypatch.setattr(pads, "place_building", lambda building, transformer: place)
    shop = {"enfusion_prefab": SO.FUEL_SHOP, "shop_group": "fuel", "center": [200.0, 262.0]}
    natural, out, _, prepared = _prepare(
        _object("fuel_canopy", 200.0, 238.0, axis_deg=90.0), buildings=[shop])
    group = prepared.groups["fuel_canopy", "node", 1]
    assert [s.prefab for s in group] == ["SO_Bensinstation_Skarmtak"] + [SL.FUEL_PUMP] * 2
    shop_box = Polygon(place.corners())
    yard = footprint(group[0]).union(shop_box).convex_hull
    assert np.ptp(_under(natural, yard)) > 0.1 and np.ptp(_under(out, yard)) < 0.01
    assert prepared.aprons["fuel_canopy", "node", 1].buffer(0.01).contains(yard)


def test_ground_too_steep_or_wet_is_left_as_it_is():
    steep = np.arange(N)[::-1, None] * CELL * 0.2 + np.zeros((N, N)), np.zeros((N, N), dtype=bool)
    natural, out, _, prepared = _prepare(_object("fuel", 200.0, 260.0), terrain=steep, roads=[])
    assert prepared.groups == {} and prepared.stats["too_steep"] == 1 and (out == natural).all()
    natural, out, _, prepared = _prepare(_object("fuel", 200.0, 240.0), wet=np.ones((N, N), dtype=bool))
    assert prepared.groups == {} and prepared.aprons == {} and (out == natural).all()


def test_a_map_without_the_pack_is_untouched():
    natural, out, _, prepared = _prepare(
        _object("bus_stop", 200.0, 206.0), _object("fuel", 100.0, 240.0, 2), packs=(SFP_OBJECTS.key,))
    assert prepared is None and (out == natural).all()
    for objects in (None, {"landmarks": {"features": [1]}, "object_packs": ()},
                    {"landmarks": None, "object_packs": PACKS}):
        assert prepare_ground_step(natural, objects, [], _Local(), {"warped_to_terrain": True},
                                   CELL, None, None, None, None) == (natural, None)


def test_the_generator_keeps_what_was_prepared_and_places_the_rest():
    from services.landmarks import StopRoad
    from tests.test_object_pack_sfp import _generator

    _, _, _, prepared = _prepare(_object("bus_stop", 200.0, 206.0), _object("fuel", 100.0, 240.0, 2))
    gen = _generator([])
    gen.prepared_ground = prepared
    spots = [_spot("bus_stop", 200.0, 206.0, 1, prefab=SL.SHELTER_TOWN, shelter=True),
             _spot("fuel", 100.0, 240.0, 2), _spot("post_box", 300.0, 215.0, 3)]
    roads = [StopRoad(LineString([(0, ROAD_Z), (SIZE, ROAD_Z)]), HALF, "secondary")]
    ready, rest = gen._prepared_landmarks(spots, roads, [])
    assert [s.kind for s in rest] == ["post_box"]
    assert ready == [s for g in (prepared.groups[k] for k in (
        ("bus_stop", "node", 1), ("fuel", "node", 2))) for s in g]
    assert len(gen._used_aprons(ready)) == 2
    # A railway the heightmap step did not know of: placed as before.
    ready, rest = gen._prepared_landmarks(spots, roads, [("ground", box(90, 230, 110, 250))])
    assert [s.kind for s in rest] == ["fuel", "post_box"]


# --- garden fences ------------------------------------------------------------------

@pytest.mark.parametrize("prefab", sorted(SO.FRONT_OPENINGS_M))
@pytest.mark.parametrize("yaw", [0.0, 37.0, 180.0])
def test_no_fence_before_a_garage_or_the_doors_of_a_terrace(prefab, yaw):
    from config.buildings import local_to_world
    from services.gardens import Plot, _openings, plot_edges

    placed = PlacedBuilding(prefab, 500.0, 500.0, 0.0, yaw)
    house = Polygon(placed.corners())
    reach = 10.0
    edge = house.buffer(reach - 0.5, join_style="mitre")
    # Its gate is at a corner, where no opening is.
    plot = Plot("a", house, reach, lawn=edge, edge=edge, whole_edge=edge,
                gate=Point(edge.exterior.coords[0]).buffer(2.0))

    def crossed(front):
        """How many of the ways straight out from the openings meet a fence."""
        fences = [e.line for e in plot_edges([plot])]
        x0, z0 = placed.origin
        out = 0
        for a, b in SO.FRONT_OPENINGS_M[prefab]:
            for x in np.linspace(a + 0.5, b - 0.5, 9):
                ends = [local_to_world(x, z, yaw) for z in (0.0, front * 40.0)]
                way = LineString([(x0 + e, z0 + n) for e, n in ends])
                out += any(way.intersects(f) for f in fences)
        return out

    front = -1 if SO.FRONTS[prefab][0] == 180.0 else 1
    ways = 9 * len(SO.FRONT_OPENINGS_M[prefab])
    assert crossed(front) == ways
    plot.openings = _openings(placed, reach)
    assert crossed(front) == 0 and crossed(-front) == ways         # the back stays closed


def test_a_base_game_house_has_only_its_gate():
    from services.gardens import _openings

    assert _openings(PlacedBuilding(SO.COTTAGE, 0.0, 0.0, 0.0, 0.0), 10.0) is None
    assert _openings(PlacedBuilding(None, 0.0, 0.0, 0.0, 0.0), 10.0) is None
