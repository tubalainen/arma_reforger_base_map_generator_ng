"""#794: ways side by side on a quay share one height.

Modelled on Stockholm's Munkbroleden: a street on top of the quay, its
sidewalk and a cycleway edge to edge outside it, and an elevation model that
falls from the street to the water over 8 m instead of at the quay's wall.
Before, the sidewalk lay 1 m and the cycleway 2 m below the street, and the
street's bed stood on the sidewalk's edge.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import services.road_bed as road_bed
from config.roads import ROAD_QUAY_EASE_GRADE
from services.coordinate_transformer import CoordinateTransformer
from services.quay_roads import raise_quay_ways
from services.road_bed import build_road_bed
from services.road_processor import classify_road_features
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 129
SIZE = (256.0, 256.0)
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3045, "north": 59.4223}
OK_M = 0.3
TOP = 4.0
SHORE_Z = 100.0                 # water south of this
# The first hangs over the water's cells. Not at 101.0: midway between a cell of
# water and one of land, the rounding differs between library versions.
CYCLE_Z, WALK_Z, STREET_Z = 101.1, 103.6, 107.5
WEST, EAST = 60.0, 200.0
# Past the ends, where the lifted ways ease back to their own ground.
SKIP = 5.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _road(transformer, oid, highway, points):
    props = {"osm_id": oid, "osm_ids": [oid], "highway": highway, "width": "",
             "bridge": "no", "tunnel": "no"}
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


def _roads(*features):
    return classify_road_features({"type": "FeatureCollection", "features": list(features)}, None, "")


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _quay(top=TOP):
    """Water at 0.8 m and lower, then a slope up to the top of the quay."""
    _, z = _grid()
    ground = np.interp(z, [80.0, SHORE_Z, SHORE_Z + 8.0], [-1.0, 0.8, top]).astype(np.float32)
    return ground, z <= SHORE_Z


def _line(z, west=WEST, east=EAST):
    return [(west, z), (east, z)]


def _three(transformer, street="unclassified"):
    return _roads(
        _road(transformer, 1, street, _line(STREET_Z)),
        _road(transformer, 2, "footway", _line(WALK_Z)),
        _road(transformer, 3, "cycleway", _line(CYCLE_Z)),
    )


def _across(terrain, z, half, west=WEST + SKIP, east=EAST - SKIP):
    """The centre line's height and the ground over it at the worse edge."""
    x = np.arange(west, east, 0.5)
    ground = np.asarray(terrain, dtype=np.float64)
    at = lambda dz: sample_surface_local(ground, x, np.full_like(x, z + dz), SIZE)  # noqa: E731
    centre = at(0.0)
    return centre, np.maximum(at(-half), at(half)) - centre


@pytest.fixture
def as_before(monkeypatch):
    monkeypatch.setattr(road_bed, "raise_quay_ways", lambda pieces, keep, lay, *a: (lay, None))


class TestOnTheQuay:
    def test_as_before_the_streets_bed_stood_on_the_sidewalk(self, transformer, as_before):
        ground, water = _quay()
        bedded, stats = build_road_bed(ground, _three(transformer), transformer, CELL, protect_mask=water)
        assert _across(bedded, WALK_Z, 1.25)[1].max() > 0.5
        assert "quays" not in stats

    def test_the_three_ways_share_the_streets_height(self, transformer):
        ground, water = _quay()
        bedded, stats = build_road_bed(ground, _three(transformer), transformer, CELL, protect_mask=water)
        for z, half in ((STREET_Z, 1.75), (WALK_Z, 1.25), (CYCLE_Z, 1.5)):
            centre, over = _across(bedded, z, half)
            assert over.max() <= OK_M, z
            assert np.abs(centre - TOP).max() <= OK_M, z        # and none hangs over the slope
        assert stats["quays"]["ways_raised"] == 2
        assert 1.5 < stats["quays"]["max_raise_m"] < 3.0

    def test_the_water_is_filled_under_the_carriageway_only(self, transformer):
        ground, water = _quay()
        bedded, _ = build_road_bed(ground, _three(transformer), transformer, CELL, protect_mask=water)
        _, z = _grid()
        beyond = water & (z < CYCLE_Z - 1.5 - 1.0)
        assert beyond.any()
        assert np.array_equal(bedded[beyond], ground[beyond])

    def test_streets_that_end_at_the_cycleway_are_met_at_their_height(self, transformer):
        """Two stubs against the cycleway, past where the others run along it:
        between them it dipped to its own ground."""
        ground, water = _quay()
        roads = _roads(
            _road(transformer, 1, "unclassified", _line(STREET_Z, 60.0, 120.0)),
            _road(transformer, 2, "footway", _line(WALK_Z, 60.0, 120.0)),
            _road(transformer, 3, "cycleway", _line(CYCLE_Z)),
            _road(transformer, 4, "unclassified", [(130.0, CYCLE_Z + 1.6), (130.0, 160.0)]),
            _road(transformer, 5, "unclassified", [(144.0, CYCLE_Z + 1.6), (144.0, 160.0)]),
        )
        bedded, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water)
        # 7 m from either, at 10 %.
        assert _across(bedded, CYCLE_Z, 1.5, 130.0, 144.0)[0].min() >= _across(
            bedded, CYCLE_Z, 1.5, 130.0, 131.0)[0].min() - 1.0


    def test_past_the_end_it_is_let_down_at_the_grade(self, transformer):
        """The cycleway goes on 60 m past the others, and cuts a corner of
        the water on the way: no gap in its bed, and no steeper than 10 %."""
        ground, water = _quay()
        x, z = _grid()
        corner = (np.abs(x - 126.0) <= 2.0) & (z <= CYCLE_Z + 1.5)
        water |= corner
        ground[corner] = 0.8
        roads = _roads(
            # First, so it is lifted again when the footway has been.
            _road(transformer, 3, "cycleway", _line(CYCLE_Z)),
            _road(transformer, 1, "unclassified", _line(STREET_Z, 60.0, 120.0)),
            _road(transformer, 2, "footway", _line(WALK_Z, 60.0, 120.0)),
        )
        bedded, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water)
        centre, _ = _across(bedded, CYCLE_Z, 1.5, 116.0, 160.0)
        assert centre[0] > TOP - OK_M and centre[-1] < TOP - 1.5
        assert np.abs(centre[8:] - centre[:-8]).max() / 4.0 <= ROAD_QUAY_EASE_GRADE + 0.03


class TestLeftAlone:
    def _same(self, transformer, monkeypatch, ground, roads, water):
        now, stats = build_road_bed(ground, roads, transformer, CELL, protect_mask=water)
        monkeypatch.setattr(road_bed, "raise_quay_ways", lambda pieces, keep, lay, *a: (lay, None))
        before, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water)
        assert stats is not None and not np.array_equal(now, ground)     # a bed was laid
        assert "quays" not in stats
        assert np.array_equal(now, before)

    def test_away_from_the_water(self, transformer, monkeypatch):
        ground, _ = _quay()
        far = _grid()[1] <= 60.0
        self._same(transformer, monkeypatch, ground, _three(transformer), far)

    def test_a_terrace_more_than_the_largest_lift_above(self, transformer, monkeypatch):
        ground, water = _quay(top=9.0)
        roads = _roads(
            _road(transformer, 1, "unclassified", _line(106.0)),
            _road(transformer, 3, "cycleway", _line(CYCLE_Z)),
        )
        self._same(transformer, monkeypatch, ground, roads, water)

    @pytest.mark.parametrize("off, raised", [(0.0, True), (24.0, False)])
    def test_a_path_that_leaves_the_street_for_the_shore(self, off, raised):
        """Within reach of the street for 12 m, but not along it."""
        def way(highway, start, degrees, length, height):
            s = np.arange(0.0, length + 0.5, 1.0)
            return SimpleNamespace(
                feature={"properties": {"highway": highway}}, rail=False, width=3.0, s=s,
                x=start[0] + s * np.cos(np.radians(degrees)), z=start[1] + s * np.sin(np.radians(degrees)),
                profile=np.full(len(s), height), valid=np.ones(len(s), dtype=bool),
            )

        water = _grid()[1] <= SHORE_Z
        keep = np.where(_grid()[1] <= SHORE_Z + 8.0, 0.0, 1.0)
        pieces = [way("unclassified", (60.0, 105.0), 0.0, 100.0, 4.0),
                  way("footway", (100.0, 105.0 if off else 101.0), -off, 12.0, 2.0)]
        _, stats = raise_quay_ways(pieces, keep, keep, water, SIZE, CELL)
        assert (stats is not None) == raised
        assert pieces[1].profile.max() == (4.0 if raised else 2.0)

    def test_a_street_beside_it_for_a_few_metres_only(self, transformer, monkeypatch):
        ground, water = _quay()
        roads = _roads(
            _road(transformer, 1, "unclassified", [(100.0, 106.0), (106.0, 106.0), (106.0, 160.0)]),
            _road(transformer, 2, "footway", _line(102.5)),
        )
        self._same(transformer, monkeypatch, ground, roads, water)

    def test_a_street_below_a_path(self, transformer, monkeypatch):
        ground, water = _quay()
        roads = _roads(
            _road(transformer, 1, "unclassified", _line(CYCLE_Z + 0.5)),
            _road(transformer, 2, "footway", _line(STREET_Z - 1.0)),
        )
        self._same(transformer, monkeypatch, ground, roads, water)


def test_a_stream_is_never_filled(transformer):
    """Three cells of water between two banks: the lifted way keeps off it."""
    _, z = _grid()
    ground = np.interp(z, [90.0, 95.0, 100.0, 108.0], [3.0, 0.5, 0.8, TOP]).astype(np.float32)
    stream = (z >= 94.0) & (z <= SHORE_Z)
    bedded, stats = build_road_bed(ground, _three(transformer), transformer, CELL, protect_mask=stream)
    assert stats["quays"]["ways_raised"] == 2
    assert np.array_equal(bedded[stream], ground[stream])
