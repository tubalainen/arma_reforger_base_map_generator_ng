"""
#804: the railway bed at a tunnel that OSM maps too far into the hill.

The bed ends on the ground at its last point. That point lay up the hillside,
and the bed climbed to it from 100 m away: 4 m too high at a mouth on
Bergensbanen at Reimegrend, up to 6.5 m between two short tunnels.
"""

import numpy as np
import pytest

from config.railways import RAIL_TUNNEL_PROP
from services import rail_bed
from services.coordinate_transformer import CoordinateTransformer
from services.forest_planter import TerrainHeights
from services.railways import bed_features, rail_kind
from services.road_bed import build_road_bed

CELL, N, SIZE = 2.0, 1025, (2048.0, 2048.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}
Z = 1000.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _built(transformer, into_m, grade=0.02, flip=False):
    """The line at ``grade`` to a hill that rises 1:2 from x 1000 to 1100
    and falls again; its tunnel starts ``into_m`` past the hill's foot.
    Returns the line's own height and the finished bed's, before the foot."""
    x = np.tile(np.arange(N) * CELL, (N, 1))
    ground = (80.0 - grade * x + np.clip(np.minimum(x - 1000.0, 1200.0 - x), 0.0, 100.0) / 2.0).astype(np.float32)

    def way(x0, x1, **tags):
        xs = np.append(np.arange(x0, x1, 20.0), x1)
        props = {"railway": "rail", "bridge": "no", "tunnel": "no", **tags}
        props["rail_kind"] = rail_kind(props)
        coords = [list(transformer.local_to_wgs84(float(v), Z)) for v in xs]
        return {"type": "Feature", "properties": props,
                "geometry": {"type": "LineString", "coordinates": coords[::-1] if flip else coords}}

    line = {"type": "FeatureCollection", "features": [
        way(100.0, 1000.0 + into_m), way(1000.0 + into_m, 1200.0, tunnel="yes"), way(1200.0, 1900.0)]}
    feats = bed_features(line, track=True)
    assert sorted(len(f["properties"][RAIL_TUNNEL_PROP]) for f in feats["features"]) == [1, 1]
    bed, _ = build_road_bed(ground, feats, transformer, CELL)
    at = np.arange(840.0, 997.0, 4.0)
    return 80.0 - grade * at, TerrainHeights(bed, CELL).at(at, np.full(len(at), Z)), bed


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("into_m", [6.0, 12.0])
def test_the_bed_keeps_the_lines_grade_up_to_the_hill(transformer, monkeypatch, into_m, flip):
    own, bed, _ = _built(transformer, into_m, flip=flip)
    assert np.abs(bed - own).max() < 0.4
    monkeypatch.setattr(rail_bed, "level_tunnel_mouths", lambda *a: 0)
    own, bed, _ = _built(transformer, into_m, flip=flip)
    assert (bed - own).max() > 1.2


def test_a_mouth_at_the_foot_of_the_hill_is_left_as_it_was(transformer, monkeypatch):
    _, _, new = _built(transformer, 0.0)
    monkeypatch.setattr(rail_bed, "level_tunnel_mouths", lambda *a: 0)
    _, _, old = _built(transformer, 0.0)
    assert np.array_equal(new, old)
