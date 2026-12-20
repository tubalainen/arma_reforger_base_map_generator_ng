"""#662: a side road lies on the more important road's bed near their junction.

The bed of the more important road is laid last, level across it, out to its
built width / 2 + ``ROAD_BED_MARGIN_M`` and blended away over its shoulder.
The side road shared that road's height only at the junction's point and left
it on its own grade, and its spline read the ground every 8 m: for the first
metres the ground (the main road's bed) stood above a side road that fell
away, 0.19 m at 5 m on SE_59N_15E's 4 % gravel road, and a side road that
climbed hung over it.

Two parts, tested here on a street on a 3 % grade with a 6 % side road:

1. ``road_bed._join_at_junctions`` holds the side road on the street's bed
   height for as long as its centre line runs on the street's level bed, and
   eases it back to its own profile from the bed's edge.
2. the spline writer reads the heights every 2 m near a junction, so the
   simplifier keeps the points that hold the spline on that ground.
"""

import re

import numpy as np
import pytest

import services.road_bed as road_bed
from config.roads import (
    ROAD_BED_JUNCTION_BLEND_M,
    ROAD_BED_MARGIN_M,
    ROAD_JUNCTION_SAMPLE_REACH_M,
    ROAD_JUNCTION_SAMPLE_STEP_M,
    ROAD_SURFACE_PROP,
    ROAD_WIDTH_PROP,
)
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _join_at_junctions, _pieces, build_road_bed
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}
NODE = (500.0, 500.0)
STREET_W, SIDE_W = 8.0, 4.5
FLAT = STREET_W / 2.0 + ROAD_BED_MARGIN_M           # the street's level bed: 6 m


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _ground(side_grade=-0.06):
    """A street that climbs 3 % northwards; east of it the ground falls (or
    climbs) at ``side_grade`` along the side road."""
    x, z = _grid()
    return 60.0 + 0.03 * z + side_grade * (x - 500.0)


def _feature(transformer, points_xz, highway, width):
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points_xz]
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"highway": highway, ROAD_SURFACE_PROP: "asphalt", ROAD_WIDTH_PROP: width}}


def _street(transformer, highway="residential", width=STREET_W):
    return _feature(transformer, [(500.0, float(z)) for z in range(100, 925, 8)], highway, width)


def _side(transformer, angle_deg=90.0, length=200, highway="service", width=SIDE_W):
    """A side road from the street's vertex at ``NODE``, leaving it at
    ``angle_deg`` to the street (90: straight east)."""
    a = np.radians(angle_deg)
    return _feature(
        transformer,
        [(NODE[0] + d * np.sin(a), NODE[1] + d * np.cos(a)) for d in range(0, length, 8)],
        highway, width,
    )


def _collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _along_side(terrain, s, offset=0.0):
    """The ground on the eastward side road's centre line ``s`` metres from
    the junction (``offset`` metres to the north of it)."""
    s = np.asarray(s, dtype=np.float64)
    return sample_surface_local(terrain, NODE[0] + s, np.full_like(s, NODE[1] + offset), SIZE)


@pytest.fixture
def no_hold(monkeypatch):
    """v1.51.1: the side road shares the street's height at the point only."""
    monkeypatch.setattr(road_bed, "_held_span", lambda *a, **k: None)


# ---------------------------------------------------------------------------
# 1. The bed
# ---------------------------------------------------------------------------

class TestTheSideRoadsProfile:
    def _profiles(self, transformer, side_grade=-0.06, **side):
        ground = _ground(side_grade)
        pieces = _pieces(
            _collection(_street(transformer), _side(transformer, **side)),
            transformer, ground, None, CELL,
        )
        assert len(pieces) == 2
        own = pieces[1].profile.copy()
        _join_at_junctions(pieces)
        return pieces, own

    def test_as_shipped_the_side_road_leaves_the_point_on_its_own_grade(self, transformer, no_hold):
        """The defect is in the profile: at the edge of the street's level
        bed the side road is 0.36 m under the street's height, which is the
        ground's there."""
        pieces, _ = self._profiles(transformer)
        street, side = pieces
        at_node = float(np.interp(400.0, street.s, street.profile))
        assert at_node - float(np.interp(FLAT, side.s, side.profile)) > 0.3

    def test_it_holds_the_streets_height_across_the_streets_bed(self, transformer):
        pieces, _ = self._profiles(transformer)
        street, side = pieces
        at_node = float(np.interp(400.0, street.s, street.profile))
        on_bed = side.s <= FLAT - 0.5
        assert on_bed.sum() >= 5                                   # presence
        assert np.abs(side.profile[on_bed] - at_node).max() < 0.005

    def test_it_is_eased_back_from_the_beds_edge(self, transformer):
        pieces, own = self._profiles(transformer)
        _, side = pieces
        gap = side.profile - own
        edge = int(np.argmin(np.abs(side.s - FLAT)))
        assert gap[edge] > 0.3                         # 6 % over 6 m, to make up
        # Straight down to nothing over the blend, no step anywhere.
        ease = (side.s >= side.s[edge]) & (side.s <= side.s[edge] + ROAD_BED_JUNCTION_BLEND_M)
        want = gap[edge] * (1.0 - (side.s[ease] - side.s[edge]) / ROAD_BED_JUNCTION_BLEND_M)
        assert np.abs(gap[ease] - want).max() < 0.02
        beyond = side.s > side.s[edge] + ROAD_BED_JUNCTION_BLEND_M + 1.0
        assert beyond.any() and np.abs(gap[beyond]).max() < 1e-6
        assert np.abs(np.diff(side.profile)).max() < 0.12          # 1 m stations

    def test_the_street_keeps_its_profile(self, transformer):
        ground = _ground()
        alone = _pieces(_collection(_street(transformer)), transformer, ground, None, CELL)
        pieces, _ = self._profiles(transformer)
        assert np.array_equal(pieces[0].profile, alone[0].profile)

    def test_a_side_road_that_climbs_is_held_down_the_same_way(self, transformer):
        pieces, own = self._profiles(transformer, side_grade=0.06)
        street, side = pieces
        at_node = float(np.interp(400.0, street.s, street.profile))
        on_bed = side.s <= FLAT - 0.5
        assert np.abs(side.profile[on_bed] - at_node).max() < 0.005
        assert (side.profile - own)[int(np.argmin(np.abs(side.s - FLAT)))] < -0.3

    def test_at_an_angle_it_takes_the_bed_abreast_of_it(self, transformer):
        """Leaving at 30 degrees the side road runs 12 m on the street's
        bed, and the street has climbed under it: the height is the
        street's abreast of each station, not the junction's."""
        pieces, _ = self._profiles(transformer, angle_deg=30.0)
        street, side = pieces
        a = np.radians(30.0)
        reach = FLAT / np.sin(a)                                    # 12 m
        on_bed = (side.s > 2.0) & (side.s <= reach - 1.0)
        assert on_bed.sum() >= 8
        abreast = np.interp(400.0 + side.s[on_bed] * np.cos(a), street.s, street.profile)
        assert np.abs(side.profile[on_bed] - abreast).max() < 0.01
        at_node = float(np.interp(400.0, street.s, street.profile))
        assert np.abs(abreast - at_node).max() > 0.2               # it does differ

    def test_a_stub_that_never_leaves_the_bed_is_left_as_it_was(self, transformer, monkeypatch):
        """4 m of side road, all of it on the street's bed: nothing to ease
        on, and a bridge's end may be seated on its far end (#447)."""
        def stub():
            ground = _ground()
            pieces = _pieces(
                _collection(_street(transformer),
                            _feature(transformer, [NODE, (504.0, 500.0)], "service", SIDE_W)),
                transformer, ground, None, CELL,
            )
            _join_at_junctions(pieces)
            return pieces[1].profile.copy()

        held = stub()
        monkeypatch.setattr(road_bed, "_held_span", lambda *a, **k: None)
        assert np.array_equal(held, stub())

    def test_roads_of_one_class_and_width_still_meet_in_the_middle(self, transformer, monkeypatch):
        """Neither is laid over the other: the rule asks nothing of them."""
        def joined():
            ground = _ground()
            pieces = _pieces(
                _collection(_street(transformer),
                            _side(transformer, highway="residential", width=STREET_W)),
                transformer, ground, None, CELL,
            )
            _join_at_junctions(pieces)
            return [p.profile.copy() for p in pieces]

        now = joined()
        monkeypatch.setattr(
            road_bed, "_held_span",
            lambda *a, **k: pytest.fail("no road here is laid over the other"),
        )
        for a, b in zip(now, joined()):
            assert np.array_equal(a, b)


class TestTheGround:
    def test_as_shipped_the_bed_steps_down_at_the_streets_shoulder(self, transformer, no_hold):
        after, _ = build_road_bed(
            _ground(), _collection(_street(transformer), _side(transformer)), transformer, CELL,
        )
        # Level for 6 m, then 0.55 m down within the 4 m shoulder: 14 % on
        # a 6 % road.
        drop = float(_along_side(after, FLAT) - _along_side(after, FLAT + 4.0))
        assert drop > 0.5

    def test_the_side_road_falls_away_from_the_beds_edge_on_an_even_grade(self, transformer):
        after, _ = build_road_bed(
            _ground(), _collection(_street(transformer), _side(transformer)), transformer, CELL,
        )
        s = np.arange(0.0, 40.0, 1.0)
        ground = _along_side(after, s)
        # Over any 4 m at most 10.5 % (its own 6 %, the ease of 0.36 m over
        # 15 m, and the street's shoulder letting go of it); as shipped the
        # shoulder's 4 m fell at 14 %.
        fall = (ground[:-4] - ground[4:]) / 4.0
        assert fall.max() < 0.11
        assert np.diff(ground).max() < 0.005                       # never back up

    def test_the_streets_own_ground_is_not_moved(self, transformer, monkeypatch):
        """The more important road's level bed is the same to the millimetre
        with the hold and without: only its shoulder and the side road move."""
        roads = _collection(_street(transformer), _side(transformer))
        with_hold, _ = build_road_bed(_ground(), roads, transformer, CELL)
        monkeypatch.setattr(road_bed, "_held_span", lambda *a, **k: None)
        without, _ = build_road_bed(_ground(), roads, transformer, CELL)
        x, _ = _grid()
        level = np.abs(x - 500.0) <= FLAT
        moved = np.abs(with_hold - without)
        assert moved.max() > 0.2                                   # the rule did act
        assert moved[level].max() < 1e-4
        assert moved[np.abs(x - 500.0) > FLAT + 4.0 + ROAD_BED_JUNCTION_BLEND_M + SIDE_W + 6.0].max() == 0.0


# ---------------------------------------------------------------------------
# 2. The spline
# ---------------------------------------------------------------------------

def _road_data(feature, prefab, highway, width):
    return {
        "osm_id": id(feature) % 10**9, "name": "", "highway_type": highway, "surface": "asphalt",
        "width_m": width, "built_width_m": width, "is_bridge": False, "is_tunnel": False,
        "enfusion_prefab": prefab,
        "spline_points": [{"x": c[0], "y": c[1], "z": 0} for c in feature["geometry"]["coordinates"]],
    }


def _generator(transformer, elevation, roads):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 200,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": BBOX},
        },
        road_data={"roads": roads},
        transformer=transformer,
        elevation_array=elevation,
    )
    gen._reset_naming_state()
    return gen


def _written_splines(layer):
    """Per spline of a roads.layer: its points and tangents, absolute."""
    out = []
    for block in re.split(r"\nSplineShapeEntity ", "\n" + layer)[1:]:
        origin = np.array(list(map(float, re.search(r"\n coords ([-\d. ]+)", block).group(1).split())))
        shape = block[:block.index("RoadGeneratorEntity")]
        pos = [list(map(float, m)) for m in re.findall(r"Position ([-\d.]+) ([-\d.]+) ([-\d.]+)", shape)]
        tin = [list(map(float, m)) for m in re.findall(r"InTangent ([-\d.]+) ([-\d.]+) ([-\d.]+)", shape)]
        tout = [list(map(float, m)) for m in re.findall(r"OutTangent ([-\d.]+) ([-\d.]+) ([-\d.]+)", shape)]
        assert len(pos) == len(tin) == len(tout) >= 2
        out.append((origin + np.array(pos), np.array(tin), np.array(tout)))
    return out


def _curve(points, tin, tout, step=0.25):
    """The cubic Hermite curve Workbench draws through a spline's points."""
    out = []
    for a in range(len(points) - 1):
        p0, p1, m0, m1 = points[a], points[a + 1], tout[a], tin[a + 1]
        n = max(2, int(np.linalg.norm(p1 - p0) / step))
        for t in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append((2 * t**3 - 3 * t**2 + 1) * p0 + (t**3 - 2 * t**2 + t) * m0
                       + (-2 * t**3 + 3 * t**2) * p1 + (t**3 - t**2) * m1)
    out.append(points[-1])
    return np.array(out)


def _side_spline_generator(transformer, side_grade=-0.06):
    street, side = _street(transformer), _side(transformer)
    ground, _ = build_road_bed(_ground(side_grade), _collection(street, side), transformer, CELL)
    gen = _generator(transformer, ground, [
        _road_data(street, "RG_Road_Asphalt_E_01_Narrow", "residential", STREET_W),
        _road_data(side, "RG_Road_Forest_01", "service", SIDE_W),
    ])
    gen.ground_for_test = ground
    return gen


def _side_spline(transformer, side_grade=-0.06):
    """``(ground, the side road's spline as written)`` for the junction."""
    gen = _side_spline_generator(transformer, side_grade)
    ground = gen.ground_for_test
    splines = _written_splines(gen._generate_roads_layer())
    assert len(splines) == 2
    (written,) = [s for s in splines if abs(s[0][0][0] - NODE[0]) < 0.01 and abs(s[0][0][2] - NODE[1]) < 0.01]
    return ground, written, gen


def _off_the_ground(ground, written, reach=30.0):
    """Ground minus the spline's curve along its first ``reach`` metres."""
    curve = _curve(*written)
    near = curve[:, 0] - NODE[0] <= reach
    return sample_surface_local(ground, curve[near, 0], curve[near, 2], SIZE) - curve[near, 1]


class TestTheSpline:
    def test_as_shipped_the_ground_stands_over_the_side_road(self, transformer, monkeypatch):
        """Both halves off: the profile leaves the point on its own grade
        and the spline reads the ground every 8 m. The ground is 0.15 m
        above the road's centre line, and the road 0.2 m over the ground
        further on."""
        from services.enfusion_project_generator import EnfusionProjectGenerator

        monkeypatch.setattr(road_bed, "_held_span", lambda *a, **k: None)
        monkeypatch.setattr(
            EnfusionProjectGenerator, "_sample_near_junctions",
            lambda self, points, local_points, junctions: local_points,
        )
        ground, written, _ = _side_spline(transformer)
        off = _off_the_ground(ground, written)
        assert off.max() > 0.12 and off.min() < -0.15

    def test_the_bed_alone_does_not_bring_the_spline_onto_it(self, transformer, monkeypatch):
        """The hold without the samples: the bed's edge still falls
        between two 8 m points, and the road hangs 0.1 m over the ground."""
        from services.enfusion_project_generator import EnfusionProjectGenerator

        monkeypatch.setattr(
            EnfusionProjectGenerator, "_sample_near_junctions",
            lambda self, points, local_points, junctions: local_points,
        )
        ground, written, _ = _side_spline(transformer)
        assert np.abs(_off_the_ground(ground, written)).max() > 0.09

    def test_the_samples_alone_leave_the_step_at_the_shoulder(self, transformer, no_hold):
        """The samples without the hold: the spline follows the ground to
        the simplifier's 5 cm, down the 14 % step the bed had there."""
        ground, written, _ = _side_spline(transformer)
        assert np.abs(_off_the_ground(ground, written)).max() > 0.045
        curve = _curve(*written)
        s = curve[:, 0] - NODE[0]
        y = np.interp(np.arange(0.0, 30.0), s, curve[:, 1])
        assert ((y[:-4] - y[4:]) / 4.0).max() > 0.125

    @pytest.mark.parametrize("side_grade", [-0.06, 0.06, -0.02])
    def test_the_side_road_lies_on_its_ground(self, transformer, side_grade):
        ground, written, gen = _side_spline(transformer, side_grade)
        off = _off_the_ground(ground, written)
        assert len(off) > 100
        # The simplifier's 5 cm (ROAD_VERTICAL_TOLERANCE_M, which a 2 % road
        # uses up) and a centimetre for the curve between the points.
        assert np.abs(off).max() < 0.06
        assert gen.road_points_sampled_at_junctions > 0

    def test_the_junctions_point_is_where_it_was(self, transformer, monkeypatch):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        ground, written, _ = _side_spline(transformer)
        first = written[0][0]
        assert first[0] == pytest.approx(NODE[0], abs=0.002)
        assert first[2] == pytest.approx(NODE[1], abs=0.002)
        assert first[1] == pytest.approx(float(sample_surface_local(ground, *NODE, SIZE)), abs=0.002)
        monkeypatch.setattr(
            EnfusionProjectGenerator, "_sample_near_junctions",
            lambda self, points, local_points, junctions: local_points,
        )
        _, before, _ = _side_spline(transformer)
        assert np.array_equal(before[0][0], first)
        assert np.array_equal(before[0][-1], written[0][-1])       # and its far end

    def test_the_samples_stay_near_the_junction(self, transformer):
        """Read every 2 m within 20 m of the shared point, on the road's
        own line, its own points kept; nothing further out."""
        street, side = _street(transformer), _side(transformer)
        roads = [_road_data(street, "RG_Road_Asphalt_E_01_Narrow", "residential", STREET_W),
                 _road_data(side, "RG_Road_Forest_01", "service", SIDE_W)]
        ground = _ground()
        gen = _generator(transformer, ground, roads)
        junctions = gen._road_junction_keys(roads)
        assert len(junctions) == 1
        points = roads[1]["spline_points"]
        local = transformer.transform_points(points, elevation_array=ground)
        sampled = gen._sample_near_junctions(points, local, junctions)
        assert [p for p in sampled if p in local] == local          # kept, in order
        new = [p for p in sampled if p not in local]
        assert len(new) == 8                                        # 3 between 8 m points, to 20 m
        s = np.array([p["x"] - NODE[0] for p in sampled])
        assert np.all(np.diff(s) > 0)
        assert np.diff(s[s <= ROAD_JUNCTION_SAMPLE_REACH_M]).max() <= ROAD_JUNCTION_SAMPLE_STEP_M + 0.01
        assert max(p["x"] for p in new) - NODE[0] <= ROAD_JUNCTION_SAMPLE_REACH_M
        for p in new:
            assert p["z"] == pytest.approx(NODE[1], abs=0.01)
            assert p["y"] == pytest.approx(
                float(sample_surface_local(ground, p["x"], p["z"], SIZE)), abs=0.002)

    def test_a_road_that_meets_no_other_gets_no_sample(self, transformer):
        side = _side(transformer)
        roads = [_road_data(side, "RG_Road_Forest_01", "service", SIDE_W)]
        gen = _generator(transformer, _ground(), roads)
        assert gen._road_junction_keys(roads) == set()
        gen._generate_roads_layer()
        assert gen.road_points_sampled_at_junctions == 0

    def test_a_bridge_ways_end_is_no_junction(self, transformer):
        """A deck's end is seated and held by ``road_bridges``; the spline
        there is left to it."""
        street, side = _street(transformer), _side(transformer)
        roads = [_road_data(street, "RG_Road_Asphalt_E_01_Narrow", "residential", STREET_W),
                 dict(_road_data(side, "RG_Road_Forest_01", "service", SIDE_W), is_bridge=True)]
        gen = _generator(transformer, _ground(), roads)
        assert gen._road_junction_keys(roads) == set()

    def test_a_road_the_samples_take_over_the_cap_keeps_its_own_points(self, transformer, monkeypatch):
        """Over ``MAX_SPLINE_POINTS`` the simplifier loosens its tolerances
        for the whole road (a 2.6 km path lay 0.65 m under its ground far
        from any junction): a road the samples take there is simplified
        from its own points, as without them."""
        import services.enfusion_project_generator as epg

        calls = []
        simplify = epg.EnfusionProjectGenerator._simplify_road_polyline

        def spy(pts, max_pts=epg.MAX_SPLINE_POINTS, **kwargs):
            out = simplify(pts, max_pts=max_pts, **kwargs)
            calls.append((len(pts), max_pts, len(out)))
            return out

        monkeypatch.setattr(epg.EnfusionProjectGenerator, "_simplify_road_polyline", staticmethod(spy))
        _, _, gen = _side_spline(transformer)
        added = gen.road_points_sampled_at_junctions
        assert added > 0
        # Under the cap every road is simplified from its sampled points.
        strict, most = max((kept, n) for n, _, kept in calls)
        assert all(cap != epg.MAX_SPLINE_POINTS or kept <= cap for _, cap, kept in calls)
        assert strict > 3

        calls.clear()
        monkeypatch.setattr(epg, "MAX_SPLINE_POINTS", strict - 1)
        gen = _side_spline_generator(transformer)
        gen._generate_roads_layer()
        fewer = [n for n, cap, _ in calls if cap == strict - 1 and n < most]
        assert fewer, calls         # the road's own points went to the simplifier
        assert gen.road_points_sampled_at_junctions < added
