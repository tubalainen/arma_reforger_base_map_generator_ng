"""#711: a road that runs along a stream, and the ways that leave it across.

Modelled on SE_59N_15E's tertiary 1125234508 beside the stream Bergsån: the
road runs 7 m from the stream, the ground falls across it towards the water,
and two service ways leave it southwards over the stream on culverts.

Before #711 the bed kept ``ROAD_BED_WATER_FEATHER_M`` off the water and its
fade, which covered the whole road: it got no bed of its own and lay tilted
on the natural slope. Where a service way left it, the strip its crossing
opens (``stream_crossings``, value 2) ran on over the tertiary, the
tertiary's stations there were taken for a crossing of its own and bridged
from stations 20 m away: a hump the width of the service way at each
junction (1.2-1.4 m on the full map).
"""

from __future__ import annotations

import numpy as np
import pytest

from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import build_road_bed
from services.road_processor import feature_built_width_m
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}
STREAM_Z = 500.0
ROAD_Z = 507.0
SERVICE_X = 500.0
FALL = 0.08                    # the ground rises 8 cm a metre away from the stream


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _ground():
    x, z = _grid()
    away = np.abs(z - STREAM_Z)
    carve = np.clip(1.0 - (away - 2.0) / 2.0, 0.0, 1.0)
    ground = 20.0 + FALL * (z - STREAM_Z) - carve
    return ground.astype(np.float32), away <= 2.0


def _way(transformer, points, highway, surface, width, osm_id):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]},
        "properties": {"highway": highway, "osm_id": osm_id, "osm_ids": [osm_id],
                       ROAD_SURFACE_PROP: surface, ROAD_WIDTH_PROP: width},
    }


def _network(transformer):
    # Along the stream from x = 430 to 570; at both ends it turns away up
    # the slope, where it has ground of its own to take a height from.
    tertiary = _way(transformer,
                    [(380.0, 535.0), (410.0, 535.0)]
                    + [(float(x), ROAD_Z) for x in range(430, 571, 10)]
                    + [(590.0, 535.0), (640.0, 535.0)],
                    "tertiary", "asphalt", 6.0, 1)
    service = _way(transformer, [(SERVICE_X, ROAD_Z), (SERVICE_X, 490.0), (SERVICE_X, 470.0)],
                   "service", "gravel", 4.5, 2)
    return {"type": "FeatureCollection", "features": [tertiary, service]}, tertiary, service


def _strip(service):
    """The open mask a narrow way's culvert gives (``crossing_open_mask``):
    its own carriageway, 16 m either side of the stream, as 2."""
    x, z = _grid()
    half = feature_built_width_m(service) / 2.0
    mask = np.zeros((N, N), dtype=np.uint8)
    mask[(np.abs(x - SERVICE_X) <= half) & (np.abs(z - STREAM_Z) <= 16.0)] = 2
    return mask


def _along(terrain, z, xs):
    return sample_surface_local(terrain, xs, np.full_like(xs, z), SIZE)


@pytest.fixture(scope="module")
def bedded(transformer):
    ground, water = _ground()
    roads, tertiary, service = _network(transformer)
    strip = _strip(service)
    out, stats = build_road_bed(
        ground, roads, transformer, CELL, protect_mask=water, open_mask=strip,
    )
    return ground, water, strip, out, feature_built_width_m(tertiary) / 2.0


def test_the_case_is_set_up(bedded):
    ground, water, strip, _, half = bedded
    xs = np.array([450.0])
    # The ground falls across the road, the strip reaches it, the water's
    # feather covers it.
    assert (_along(ground, ROAD_Z + half, xs) - _along(ground, ROAD_Z - half, xs))[0] > 0.4
    x, z = _grid()
    assert strip[(np.abs(x - SERVICE_X) < 1.0) & (np.abs(z - ROAD_Z) < 1.0)].all()
    assert ROAD_Z - half - (STREAM_Z + 2.0) < 6.0


def test_no_hump_where_the_service_way_leaves(bedded):
    ground, _, _, out, _ = bedded
    xs = np.arange(440.0, 561.0, 1.0)
    centre = _along(out, ROAD_Z, xs)
    natural = _along(ground, ROAD_Z, xs)
    # The natural ground is level along the road; so is the road.
    assert np.ptp(natural) < 0.01
    assert np.abs(centre - natural).max() <= 0.08


def test_the_road_has_its_own_level_bed_beside_the_water(bedded):
    _, _, _, out, half = bedded
    xs = np.array([450.0, 470.0, 530.0, 550.0])
    left = _along(out, ROAD_Z - half, xs)
    right = _along(out, ROAD_Z + half, xs)
    centre = _along(out, ROAD_Z, xs)
    assert np.abs(left - centre).max() <= 0.06
    assert np.abs(right - centre).max() <= 0.06


def test_the_water_keeps_its_carve(bedded):
    ground, water, strip, out, _ = bedded
    away = water & (strip == 0)
    assert away.any()
    assert np.abs(out - ground)[away].max() <= 1e-4
