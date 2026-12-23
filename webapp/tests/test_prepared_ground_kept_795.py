"""#795: the ground levelled for petrol stations and bus stops stays level
when a sports pitch beside it is levelled after it, and no drive to a petrol
station crosses water or a railway."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage
from shapely.geometry import LineString

from config.railways import RAIL_BED_WIDTH_PROP
from services.landmarks import footprint
from services.prepared_ground import prepare_ground, prepare_ground_step
from services.site_pads import level_site_pads_step
from tests.test_prepared_ground_766 import (
    CELL, N, PACKS, ROAD_Z, SIZE, _Local, _object, _road, _terrain, _under,
)

META = {"warped_to_terrain": True}


@pytest.fixture(autouse=True)
def _no_road_raster(monkeypatch):
    import services.heightmap_generator as hg

    monkeypatch.setattr(hg, "terrain_raster_bounds", lambda metadata, transformer: None)


def _pitch(x0, z0, x1, z1):
    ring = [[x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, z0]]
    return {"features": [{"type": "Feature", "properties": {"type": "pitch", "sport": "soccer"},
                          "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


@pytest.mark.parametrize("kind, z, gap", [
    ("fuel", 240.0, 2.0), ("fuel", 240.0, 0.5), ("fuel_canopy", 240.0, 2.0), ("bus_stop", 206.0, 0.5)])
def test_a_pitch_beside_it_leaves_the_levelled_ground(kind, z, gap):
    """Both steps in the order the heightmap runs them, on ground that falls
    3 % east."""
    ground, road = _terrain()
    ground = ground - 0.02 * np.arange(N) * CELL
    objects = {"landmarks": {"features": [_object(kind, 200.0, z, axis_deg=90.0)]},
               "object_packs": PACKS, "country": "SE"}
    out, prepared = prepare_ground_step(
        ground, objects, [], _Local(), META, CELL, None, {"features": [_road()]}, None, road)
    (group,) = prepared.groups.values()
    shape = footprint(group[0])
    before = _under(out, shape)
    x1, z1 = shape.bounds[2:]
    pitch = _pitch(x1 + gap, 215.0, x1 + 90.0, 275.0) if kind != "bus_stop" else _pitch(
        195.0, z1 + gap, 235.0, z1 + 25.0)
    after, stats = level_site_pads_step(
        out.copy(), pitch, [], _Local(), META, CELL, None, None, road, prepared=prepared)
    assert stats["levelled"] == 1 and (after != out).any()
    assert (_under(after, shape) == before).all()
    moved, _ = level_site_pads_step(out.copy(), pitch, [], _Local(), META, CELL, None, None, road)
    assert np.ptp(_under(moved, shape)) > np.ptp(before) + 0.05          # it was not left alone


def _apron(water_z=None, rail_z=None):
    ground, keep = _terrain()
    z = (N - 1 - np.arange(N))[:, None] * CELL
    wet = None
    if water_z is not None:
        wet = np.broadcast_to(np.abs(z - water_z) <= 1.0, ground.shape)
        ground = np.where(wet, ground - 1.5, ground)
        keep = keep | ndimage.binary_dilation(wet, iterations=4)
    rails = rail_z and {"features": [{
        "type": "Feature", "properties": {RAIL_BED_WIDTH_PROP: 4.0},
        "geometry": {"type": "LineString", "coordinates": [[0.0, rail_z], [SIZE, rail_z]]}}]}
    _, prepared = prepare_ground(
        ground, {"features": [_object("fuel", 200.0, 246.0)]}, [], _Local(), CELL,
        {"features": [_road()]}, PACKS, "SE", keep.copy(), wet, rail_features=rails)
    station = footprint(prepared.groups["fuel", "node", 1][0])
    return prepared.aprons["fuel", "node", 1], station, LineString([(0, ROAD_Z), (SIZE, ROAD_Z)])


@pytest.mark.parametrize("between", [{"water_z": 216.0}, {"rail_z": 216.0}])
def test_no_drive_over_a_stream_or_a_railway(between):
    apron, station, road = _apron(**between)
    assert apron.contains(station) and apron.bounds[1] > 218.0
    apron, station, road = _apron()                                       # with neither: a drive
    assert apron.contains(station) and apron.distance(road) == 0


def test_a_railway_behind_the_station_is_not_in_the_way():
    apron, _, road = _apron(rail_z=290.0)
    assert apron.distance(road) == 0
