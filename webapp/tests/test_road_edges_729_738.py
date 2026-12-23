"""#729, #738: no bank of a neighbouring road's bed on a road's edge.

Measured the way the maps are: a road is flat across its built width at the
height of the ground on its centre line, and the ground (bilinear between
the 2 m vertices) is read at its two edges.

1. The ramp from a deck goes on past an approach shorter than itself,
   through the junction it ends at and along a carriageway beside it
   (SE_59N_15E: a motorway carriageway climbing to its bridge 1 m beside the
   other one, and a slip road 1.1 m above the roads it ends at).
2. The ground between two roads side by side is shared by how near it lies
   to each: the bed laid last had it all, up to and over the other's
   carriageway.
3. A road that ends on another of its class and width yields to it there
   (SE_59N_15E: a cycleway climbing off another one at a narrow angle).
4. A path that stops beside a street, not joined to it, still comes up on
   the street's shoulder (Lillehammer).
5. By the water a road takes its own carriageway back from a lesser road's
   bed (Stockholm, Munkbroleden).
"""

import numpy as np
import pytest

import services.road_bed as road_bed
import services.road_bridges as road_bridges
from config.bridges import BRIDGE_RAMP_GRADE
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _join_at_junctions, _pieces, build_road_bed
from services.road_bridges import plan_bridges
from services.road_processor import classify_road_features
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 129
SIZE = (256.0, 256.0)
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3045, "north": 59.4223}
OK_M = 0.3          # the issues' "done when"


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _road(transformer, oid, highway, points, bridge=False):
    props = {"osm_id": oid, "osm_ids": [oid], "highway": highway, "width": "",
             "bridge": "yes" if bridge else "no", "tunnel": "no"}
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


def _roads(*features):
    return classify_road_features({"type": "FeatureCollection", "features": list(features)}, None, "")


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _edges(terrain, points, width, skip=0.0):
    """Ground over the road's surface at its worse edge, every half metre of
    the line ``points``, ``skip`` metres in from each end."""
    p = np.asarray(points, dtype=np.float64)
    at = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.arange(skip, at[-1] - skip, 0.5)
    x, z = np.interp(s, at, p[:, 0]), np.interp(s, at, p[:, 1])
    tx, tz = np.gradient(x), np.gradient(z)
    norm = np.hypot(tx, tz)
    ground = np.asarray(terrain, dtype=np.float64)
    centre = sample_surface_local(ground, x, z, SIZE)
    return np.maximum(*(
        sample_surface_local(ground, x - tz / norm * o, z + tx / norm * o, SIZE) - centre
        for o in (-width / 2.0, width / 2.0)
    ))


@pytest.fixture
def no_share(monkeypatch):
    """v2.6.0: the bed laid last takes its whole margin and shoulder, and of
    two roads of one tier the nearer one has the ground."""
    monkeypatch.setattr(road_bed, "_share", lambda outside, theirs: np.ones(len(outside), np.float32))
    monkeypatch.setattr(road_bed, "_share_with_neighbour", lambda bed, *a: bed)


# --- 1. the ramps ------------------------------------------------------------

DECK_A, DECK_B = 60.0, 70.0


def _ramp_map(transformer, onward="service", beside=False):
    """A deck lifted over a service road at x 65, its 20 m approach east to a
    junction at x 90 and ``onward`` on from there."""
    feats = [
        _road(transformer, 1, "service", [(10.0, 100.0), (DECK_A, 100.0)]),
        _road(transformer, 2, "service", [(DECK_A, 100.0), (DECK_B, 100.0)], bridge=True),
        _road(transformer, 3, "service", [(DECK_B, 100.0), (90.0, 100.0)]),
        _road(transformer, 4, onward, [(90.0, 100.0), (246.0, 100.0)]),
        _road(transformer, 5, "service", [(65.0, 40.0), (65.0, 160.0)]),
    ]
    if beside:
        # Carriageways 3.5 m wide, 1 m of ground between them.
        feats.append(_road(transformer, 6, "service", [(72.0, 104.5), (246.0, 104.5)]))
    roads = _roads(*feats)
    ground = np.full((N, N), 50.0, dtype=np.float32)
    plans, _ = plan_bridges(roads, transformer)
    return roads, ground, plans


def _seated(transformer, **kw):
    roads, ground, plans = _ramp_map(transformer, **kw)
    pieces = _pieces(roads, transformer, ground, None, CELL)
    _join_at_junctions(pieces)
    stats = road_bridges.seat_bridges(plans, pieces, ground, SIZE, "bed", cell_size_m=CELL)
    return {p.feature["properties"]["osm_id"]: p for p in pieces}, stats


class TestTheRampGoesOn:
    def test_as_shipped_the_junction_was_a_step(self, transformer, monkeypatch):
        """The defect is in the scene: the approach ends metres up."""
        monkeypatch.setattr(road_bridges, "_carry_ramps_on", lambda *a: 0)
        by_id, _ = _seated(transformer)
        assert by_id[3].profile[-1] - by_id[4].profile[0] > 1.0

    def test_the_road_on_takes_the_ramp_over(self, transformer):
        by_id, stats = _seated(transformer)
        on = by_id[4]
        assert on.profile[0] == pytest.approx(by_id[3].profile[-1], abs=0.03)
        assert np.abs(np.diff(on.profile) / np.diff(on.s)).max() <= BRIDGE_RAMP_GRADE + 1e-6
        assert on.profile[-1] == pytest.approx(50.0, abs=1e-3)      # and lands
        assert stats["ramps_carried_on"] == 1

    def test_a_more_important_road_is_not_raised(self, transformer):
        """#447 (owner): no ramp onto the street."""
        by_id, stats = _seated(transformer, onward="residential")
        assert np.abs(by_id[4].profile - 50.0).max() < 1e-6
        assert stats["ramps_carried_on"] == 0

    def test_down_a_steep_street_the_raise_lands_too(self, transformer):
        """The road on falls 10 %, more than the ramp: raised to the ramp's
        line it would leave its ground for good (Lillehammer: 111 roads
        moved for 6 decks)."""
        roads, ground, plans = _ramp_map(transformer)
        x, _ = _grid()
        ground = (ground - 0.10 * np.clip(x - 90.0, 0.0, None)).astype(np.float32)
        pieces = _pieces(roads, transformer, ground, None, CELL)
        _join_at_junctions(pieces)
        before = {p.feature["properties"]["osm_id"]: p.profile.copy() for p in pieces}
        road_bridges.seat_bridges(plans, pieces, ground, SIZE, "bed", cell_size_m=CELL)
        by_id = {p.feature["properties"]["osm_id"]: p for p in pieces}
        raised = by_id[4].profile - before[4]
        assert raised[0] > 1.0
        assert (np.diff(raised) <= 1e-9).all()
        assert raised[-1] == pytest.approx(0.0, abs=1e-6)

    def test_the_road_under_the_deck_keeps_its_clearance(self, transformer):
        by_id, _ = _seated(transformer)
        assert np.abs(by_id[5].profile - 50.0).max() < 1e-6

    def test_a_carriageway_beside_the_ramp_is_raised_with_it(self, transformer, monkeypatch):
        def worst():
            roads, ground, plans = _ramp_map(transformer, beside=True)
            bedded, _ = build_road_bed(ground, roads, transformer, CELL, bridges=plans)
            return _edges(bedded, [(80.0, 104.5), (240.0, 104.5)], 3.5).max()

        assert worst() <= OK_M
        with monkeypatch.context() as m:
            m.setattr(road_bridges, "_carry_ramps_on", lambda *a: 0)
            m.setattr(road_bed, "_share_with_neighbour", lambda bed, *a: bed)
            assert worst() > 0.5


# --- 2. two roads side by side ----------------------------------------------

def _bank(transformer, upper, gap, width_low, width_up):
    """A cycleway along z 100 on 50 m, and ``upper`` ``gap`` metres off its
    edge on ground 1.2 m higher."""
    z_up = 100.0 + width_low / 2.0 + gap + width_up / 2.0
    x, z = _grid()
    step = (z - 100.0 - width_low / 2.0) / gap
    ground = (50.0 + 1.2 * np.clip(step, 0.0, 1.0)).astype(np.float32)
    low = [(10.0, 100.0), (246.0, 100.0)]
    return ground, low, _roads(
        _road(transformer, 1, "cycleway", low),
        _road(transformer, 2, upper, [(10.0, z_up), (246.0, z_up)]),
    )


class TestSideBySide:
    @staticmethod
    def _edge(transformer, upper="residential", gap=4.0):
        ground, low, roads = _bank(transformer, upper, gap, 3.0, 5.0)
        bedded, _ = build_road_bed(ground, roads, transformer, CELL)
        # Its ends are loose (4.): the 21 m next to them stay as they were.
        return _edges(bedded, low, 3.0, skip=22.0).max()

    def test_as_shipped_the_streets_shoulder_lay_on_the_cycleway(self, transformer, no_share):
        assert self._edge(transformer) > OK_M

    def test_the_cycleway_keeps_its_own_ground(self, transformer):
        assert self._edge(transformer) <= 0.1

    def test_roads_apart_are_laid_as_before(self, transformer, monkeypatch):
        ground, _, roads = _bank(transformer, "residential", 14.0, 3.0, 5.0)
        now, _ = build_road_bed(ground, roads, transformer, CELL)
        monkeypatch.setattr(road_bed, "_share", lambda o, t: np.ones(len(o), np.float32))
        monkeypatch.setattr(road_bed, "_share_with_neighbour", lambda bed, *a: bed)
        before, _ = build_road_bed(ground, roads, transformer, CELL)
        assert np.array_equal(now, before)


# --- 3. a branch of the same class -------------------------------------------

THROUGH = [(20.0, 101.0), (128.0, 101.0), (236.0, 101.0)]


def _branch_map(transformer):
    """A cycleway on the level; a second one leaves it at 40 degrees and
    climbs 1 in 5 up a bank."""
    x, z = _grid()
    ground = (50.0 + np.clip((z - 101.0) / 0.64 * 0.20, 0.0, 6.0)).astype(np.float32)
    a = np.radians(40.0)
    side = [(128.0 + d * np.cos(a), 101.0 + d * np.sin(a)) for d in (0.0, 10.0, 25.0)]
    return ground, _roads(
        _road(transformer, 1, "cycleway", THROUGH), _road(transformer, 2, "cycleway", side))


class TestABranchOfTheSameClass:
    def test_as_shipped_it_lay_on_the_through_ways_edge(self, transformer, no_share):
        ground, roads = _branch_map(transformer)
        bedded, _ = build_road_bed(ground, roads, transformer, CELL)
        assert _edges(bedded, THROUGH, 3.0, skip=20.0).max() > OK_M

    def test_the_through_way_keeps_its_edge(self, transformer):
        ground, roads = _branch_map(transformer)
        bedded, _ = build_road_bed(ground, roads, transformer, CELL)
        assert _edges(bedded, THROUGH, 3.0, skip=20.0).max() <= OK_M

    def test_only_the_one_that_ends_there_yields(self, transformer):
        ground, roads = _branch_map(transformer)
        pieces = _pieces(roads, transformer, ground, None, CELL)
        assert road_bed._branches(pieces).tolist() == [1 * road_bed._PAIR + 0]


# --- 4. a path that stops beside a street ------------------------------------

def _stub_map(transformer):
    """A street on 52 m and a footway on 50 m that stops 3 m from its edge, past its margin."""
    x, z = _grid()
    street = [(10.0, 100.0), (246.0, 100.0)]
    ground = (50.0 + 2.0 * np.clip((x * 0 + z - 92.0) / 4.0, 0.0, 1.0)).astype(np.float32)
    foot = [(128.0, 94.5), (128.0, 20.0)]
    return ground, _roads(
        _road(transformer, 1, "footway", foot), _road(transformer, 2, "residential", street))


class TestAPathThatStopsBesideAStreet:
    def _ground_at_its_end(self, transformer):
        ground, roads = _stub_map(transformer)
        # The path's own profile runs at the foot of the bank to its end.
        ground[(_grid()[1] < 95.0)] = 50.0
        bedded, _ = build_road_bed(ground, roads, transformer, CELL)
        z = np.arange(80.0, 95.0, 0.5)
        return sample_surface_local(np.asarray(bedded, float), np.full(len(z), 128.0), z, SIZE)

    def test_it_comes_up_on_the_streets_shoulder(self, transformer, monkeypatch):
        now = self._ground_at_its_end(transformer)
        with monkeypatch.context() as m:
            m.setattr(road_bed, "_share", lambda o, t: np.ones(len(o), np.float32))
            shipped = self._ground_at_its_end(transformer)
        assert np.abs(now[-10:] - shipped[-10:]).max() < 0.1     # its last 5 m
        with monkeypatch.context() as m:
            m.setattr(road_bed, "_loose_ends", lambda pieces: [None] * len(pieces))
            shared = self._ground_at_its_end(transformer)
        assert shipped[-1] - shared[-1] > 0.3        # what it is there for

    def test_only_the_end_beside_the_street_is_loose(self, transformer):
        """Also where another path starts from the same point; a path that is
        joined to the street, and an end out in the open, are not."""
        near, far = (128.0, 95.0), (128.0, 20.0)
        roads = _roads(
            _road(transformer, 1, "footway", [near, far]),
            _road(transformer, 2, "footway", [near, (60.0, 60.0)]),
            _road(transformer, 3, "residential", [(10.0, 100.0), (200.0, 100.0), (246.0, 100.0)]),
            _road(transformer, 4, "footway", [(200.0, 100.0), (200.0, 40.0)]),
        )
        pieces = _pieces(roads, transformer, np.full((N, N), 50.0, np.float32), None, CELL)
        one, two, street, joined = road_bed._loose_ends(pieces)
        assert one[0] == two[0] == 1.0
        assert one[-1] == two[-1] == 0.0
        assert street is None and joined is None


    def test_it_takes_nothing_from_a_footway_that_runs_past_it(self, transformer):
        """A cycleway that stops at the mouth of an underpass, 2 m from a
        footway on the rim above it (Lillehammer): it laid its low bed on the
        footway's edge, and the street's shoulder did not mend it."""
        _, z = _grid()
        ground = (50.0 + 2.0 * np.clip((z - 91.0) / 4.0, 0.0, 1.0)).astype(np.float32)
        rim = [(10.0, 94.4), (246.0, 94.4)]
        roads = _roads(
            _road(transformer, 1, "footway", rim),
            _road(transformer, 2, "cycleway", [(129.0, 92.2), (129.0, 20.0)]),
            _road(transformer, 3, "primary", [(10.0, 100.0), (246.0, 100.0)]),
        )
        bedded, _ = build_road_bed(ground, roads, transformer, CELL)
        x = np.arange(125.0, 133.0, 0.5)
        centre, edge = (
            sample_surface_local(np.asarray(bedded, float), x, np.full(len(x), at), SIZE)
            for at in (94.4, 94.4 - 1.25)
        )
        assert np.abs(edge - centre).max() <= OK_M

    def test_a_path_that_joins_a_loose_end_is_loose_there_too(self, transformer):
        """It hung 1.6 m under the cycleway it joins (Lillehammer)."""
        roads = _roads(
            _road(transformer, 1, "footway", [(128.0, 92.0), (60.0, 60.0)]),
            _road(transformer, 2, "cycleway", [(128.0, 95.0), (128.0, 92.0), (128.0, 20.0)]),
            _road(transformer, 3, "residential", [(10.0, 100.0), (246.0, 100.0)]),
        )
        pieces = _pieces(roads, transformer, np.full((N, N), 50.0, np.float32), None, CELL)
        path, cycleway, street = road_bed._loose_ends(pieces)
        assert path[0] > 0.9 and cycleway[0] == 1.0
        assert path[-1] == cycleway[-1] == 0.0 and street is None


# --- 5. on a quay ------------------------------------------------------------

def test_by_the_water_a_road_keeps_its_carriageway_from_a_lesser_one(transformer):
    """A cycleway that comes out of the water at x 100 and runs on beside a
    footway 1.5 m above it: held off by the water, it left its own
    carriageway to the footway's margin."""
    x, z = _grid()
    ground = np.where(z >= 101.6, 51.5, 50.0).astype(np.float32)
    water = (x <= 100.0) & (np.abs(z - 100.0) < 4.0)
    low = [(60.0, 100.0), (246.0, 100.0)]
    roads = _roads(
        _road(transformer, 1, "cycleway", low),
        _road(transformer, 2, "footway", [(101.0, 103.2), (246.0, 103.2)]),
    )
    bedded, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water)
    line = sample_surface_local(np.asarray(bedded, float), np.arange(103.0, 110.0), np.full(7, 100.0), SIZE)
    assert np.abs(line - 50.0).max() <= 0.1
    assert np.array_equal(bedded[water], ground[water])
    assert _edges(bedded, [(103.0, 100.0), (246.0, 100.0)], 3.0).max() <= OK_M
