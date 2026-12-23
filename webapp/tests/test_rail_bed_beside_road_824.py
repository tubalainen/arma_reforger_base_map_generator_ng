"""#824: the top of a rail bed is level across its whole width. A road that
runs beside the line gives way to it; where the two meet the road keeps its
height, as before."""

import numpy as np
import pytest

from config.roads import ROAD_WIDTH_PROP
from services.railways import bed_features
from services.road_bed import build_road_bed
from tests.test_railways import CELL, _at, _fc, _grid, _line_east_west, _rail, _road, transformer  # noqa: F401

LOW, HIGH = 50.0, 51.2


def _bank(edge=502.0):
    """Flat ground, 1.2 m higher north of ``edge`` (Ringebu)."""
    _, z = _grid()
    return (LOW + (HIGH - LOW) * np.clip((z - edge) / 2.0, 0.0, 1.0)).astype(np.float32)


def _beside(transformer, z=508.5, width=12.0, x0=60, x1=961):
    return _road(transformer, [(x, z) for x in range(x0, x1, 40)], **{ROAD_WIDTH_PROP: width})


def _across(bed, x, offsets=(-4.0, -2.0, 0.0, 2.0, 4.0)):
    return [_at(bed, x, 500.0 + off) for off in offsets]


def _bed(transformer, roads, rail, ground, kind="line"):
    rails = bed_features(_fc(rail), track=True)["features"]
    rails[0]["properties"]["rail_kind"] = kind
    return build_road_bed(ground, _fc(*roads, *rails), transformer, CELL)


def test_the_bed_is_level_with_a_wide_road_beside_it(transformer):
    """The trunk road's bed reached to 0.5 m from the rails, 1.2 m up."""
    bed, stats = _bed(transformer, [_beside(transformer)], _line_east_west(transformer), _bank())
    for x in (300.0, 500.0, 700.0):
        assert np.ptp(_across(bed, x)) < 0.05
    # The road keeps its own height outside the top.
    assert abs(_at(bed, 500.0, 508.5) - HIGH) < 0.05


def test_a_road_across_the_line_without_a_shared_point_keeps_its_height(transformer):
    road = _road(transformer, [(500.0, float(z)) for z in range(301, 720, 7)])
    ground = np.full((513, 513), LOW, dtype=np.float32)
    x, _ = _grid()
    ground[np.abs(x - 500.0) < 9.0] = HIGH
    # The line's own height is an average of the ground, below the road's.
    bed, _ = _bed(transformer, [road], _line_east_west(transformer), ground)
    assert np.ptp([_at(bed, 500.0, z) for z in range(490, 511, 2)]) < 0.05
    assert abs(_at(bed, 500.0, 500.0) - HIGH) < 0.05


def test_a_road_crossing_the_line_leaves_the_bed_level_further_along(transformer):
    """The road's exception ends at the crossing: the same road, bent to run
    beside the line, gives way again."""
    road = _road(transformer, [(300.0, 440.0), (300.0, 480.0), (300.0, 508.5), (340.0, 508.5)]
                 + [(float(x), 508.5) for x in range(380, 800, 40)], **{ROAD_WIDTH_PROP: 12.0})
    bed, _ = _bed(transformer, [road], _line_east_west(transformer), _bank())
    assert np.ptp(_across(bed, 600.0)) < 0.05


def test_a_road_under_the_end_of_the_bed_is_not_filled(transformer):
    """At a rail bridge the bed ends; the road under the bridge passes just
    beyond the end and keeps its height."""
    rail = _rail(transformer, [(float(x), 500.0) for x in range(60, 461, 40)])
    road = _road(transformer, [(470.0, float(z)) for z in range(300, 720, 8)],
                 **{ROAD_WIDTH_PROP: 12.0})
    x, _ = _grid()
    ground = np.where(np.abs(x - 470.0) < 9.0, LOW - 4.0, LOW).astype(np.float32)
    bed, _ = _bed(transformer, [road], rail, ground)
    assert abs(_at(bed, 464.0, 500.0) - (LOW - 4.0)) < 0.1


def test_a_road_tunnel_under_the_line_is_not_filled(transformer):
    """The road's bed runs up to the mouth 5 m from the rails, 4 m down; the
    tunnel between the mouths has no bed of its own (Storen, Mjolfjell)."""
    def road(z0, z1, **tags):
        return _road(transformer, [(500.0, z0), (500.0, (z0 + z1) / 2), (500.0, z1)], **tags)

    x, z = _grid()
    ground = np.where((np.abs(x - 500.0) < 7.0) & (np.abs(z - 500.0) > 3.0), LOW - 4.0, LOW).astype(np.float32)
    roads = [road(300.0, 495.0), road(495.0, 505.0, tunnel="yes"), road(505.0, 700.0)]
    bed, _ = _bed(transformer, roads, _line_east_west(transformer), ground)
    assert abs(_at(bed, 500.0, 496.0) - (LOW - 4.0)) < 0.1
    assert abs(_at(bed, 500.0, 504.0) - (LOW - 4.0)) < 0.1


@pytest.mark.parametrize("old", [True, False])
def test_an_old_line_without_track_gives_way_to_the_road_on_it(transformer, old):
    rail = _line_east_west(transformer)
    bed, _ = _bed(transformer, [_beside(transformer, z=503.0, width=3.0)], rail, _bank(edge=500.0),
                  "bed" if old else "line")
    road_kept = abs(_at(bed, 500.0, 503.0) - HIGH) < 0.1
    assert road_kept is old
