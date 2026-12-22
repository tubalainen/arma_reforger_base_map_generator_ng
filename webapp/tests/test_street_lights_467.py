"""#467: street lights where the houses are, farm yard lights, and guard
rails along the outer edges of the dual carriageways."""

import math
import re

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

import config.street_lights as cfg
from config.barriers import FAMILIES, GUARD_RAIL_EDGE_M
from services import barriers as br
from services.street_lights import (
    LightBuilding,
    LightRoad,
    plan_lights,
    plan_street_lights,
    plan_yard_lights,
)

BOUNDS = (2048.0, 2048.0)


def _house(x, z, kind="detached", size=10.0, lm=""):
    return LightBuilding(box(x - size / 2, z - size / 2, x + size / 2, z + size / 2), kind, lm, size * size)


def _street(z=1000.0, x0=500.0, x1=900.0, highway="residential", half=3.0, lit="", osm_id=1):
    return LightRoad(LineString([(x0, z), (x1, z)]), half, highway, lit, "", osm_id)


def _row(z, xs, kind="detached"):
    """Houses 20 m north (z + 20) of a street along z, at each x."""
    return [_house(x, z, kind) for x in xs]


def _plan(roads, buildings, land_use=(), keep_out=()):
    stats = {"roads_lit": 0, "lit_m": 0.0, "lit_by_tag": 0, "lit_by_houses": 0,
             "lit_by_land_use": 0, "street_lamps": 0, "street_skipped": 0, "by_prefab": {},
             "farms": 0, "farms_lit": 0, "farms_no_driveway": 0, "farms_no_room": 0,
             "yard_lamps": 0}
    lamps = plan_street_lights(roads, buildings, land_use, keep_out, BOUNDS, stats)
    return lamps, stats


def _arm(lamp):
    """Where the lamp's arm (local +Z) points, as a unit (dx, dz)."""
    a = math.radians(lamp.yaw)
    return math.sin(a), math.cos(a)


# ---------------------------------------------------------------------------
# Which streets are lit
# ---------------------------------------------------------------------------

class TestWhichStreets:
    def test_residential_street_with_houses_is_lit_on_their_side(self):
        road = _street()
        lamps, stats = _plan([road], _row(1020.0, [560, 600, 640, 700, 760, 820]))
        assert len(lamps) >= int(260 // cfg.LAMP_VILLAGE.spacing_m)  # houses 560..820
        assert stats["roads_lit"] == 1 and stats["lit_by_houses"] == 1
        for lamp in lamps:
            assert lamp.prefab is cfg.LAMP_VILLAGE and lamp.kind == "street"
            # On the houses' (north) side, just outside the built edge.
            assert lamp.z == pytest.approx(1000.0 + 3.0 + cfg.LAMP_EDGE_OFFSET_M, abs=0.01)
            # The arm reaches over the road (south).
            dx, dz = _arm(lamp)
            assert dz == pytest.approx(-1.0, abs=1e-6)
        xs = sorted(lamp.x for lamp in lamps)
        gaps = np.diff(xs)
        # The stretch divides evenly into round(length / spacing) steps.
        assert gaps.min() >= 0.8 * cfg.LAMP_VILLAGE.spacing_m
        assert gaps.max() <= 1.2 * cfg.LAMP_VILLAGE.spacing_m

    def test_lamps_stand_at_vanillas_spacing(self):
        # 2026-12-17 (E2E): twice as many lamps as the sparser factor 2.0,
        # i.e. vanilla's 26 m (E_01) and 36 m (E_02/E_03) rows.
        assert cfg.LAMP_VILLAGE.spacing_m == pytest.approx(26.0)
        assert cfg.LAMP_STREET.spacing_m == pytest.approx(36.0)
        assert cfg.LAMP_MAIN.spacing_m == pytest.approx(36.0)
        assert cfg.LAMP_MIN_GAP_M < cfg.LAMP_VILLAGE.spacing_m
        # An 800 m street lined with houses: round(800 / 26) = 31 lamps
        # (62 m spacing gave 15).
        road = _street(x0=300.0, x1=1100.0)
        lamps, stats = _plan([road], [_house(x, 1020.0) for x in range(320, 1100, 30)])
        assert stats["street_skipped"] == 0
        assert len(lamps) == round(800.0 / 26.0)

    def test_houses_on_the_south_put_the_lamps_south(self):
        lamps, _ = _plan([_street()], _row(980.0, [560, 600, 640, 700, 760, 820]))
        assert lamps and all(lamp.z < 1000.0 for lamp in lamps)
        assert all(_arm(lamp)[1] == pytest.approx(1.0, abs=1e-6) for lamp in lamps)

    @pytest.mark.parametrize("houses", [0, 1])
    def test_residential_street_without_houses_is_dark(self, houses):
        lamps, stats = _plan([_street()], _row(1020.0, [600][:houses]))
        assert lamps == [] and stats["roads_lit"] == 0

    def test_a_long_residential_road_is_lit_only_by_its_houses(self):
        road = _street(x0=100.0, x1=1900.0)
        lamps, _ = _plan([road], _row(1020.0, [1000, 1040]))
        xs = [lamp.x for lamp in lamps]
        assert xs and min(xs) >= 1040 - cfg.LIT_WINDOW_M - 2 and max(xs) <= 1000 + cfg.LIT_WINDOW_M + 2

    @pytest.mark.parametrize("kind,lit", [("retail", True), ("apartments", True), ("school", True),
                                           ("yes", False), ("garage", False)])
    def test_town_buildings_count(self, kind, lit):
        lamps, _ = _plan([_street()], _row(1020.0, [560, 600, 640, 700], kind=kind))
        assert bool(lamps) is lit

    def test_houses_far_from_the_street_do_not_light_it(self):
        lamps, _ = _plan([_street()], _row(1000.0 + cfg.LIT_DWELLING_REACH_M + 15, range(540, 880, 30)))
        assert lamps == []

    def test_outbuildings_are_not_houses(self):
        lamps, _ = _plan([_street()], _row(1020.0, range(540, 880, 30), kind="outbuilding"))
        assert lamps == []

    def test_rural_road_with_scattered_houses_is_dark(self):
        road = _street(x0=100.0, x1=1900.0, highway="unclassified")
        # A farm every 300 m: never four within 60 m either way.
        lamps, _ = _plan([road], _row(1020.0, range(200, 1900, 300)))
        assert lamps == []

    def test_through_road_is_lit_only_where_the_houses_stand(self):
        road = _street(x0=100.0, x1=1900.0, highway="tertiary", half=3.5)
        village = list(range(900, 1100, 25))
        lamps, stats = _plan([road], _row(1020.0, village))
        assert lamps and all(lamp.prefab is cfg.LAMP_STREET for lamp in lamps)
        xs = [lamp.x for lamp in lamps]
        assert min(xs) >= 900 - cfg.LIT_WINDOW_M - 1 and max(xs) <= 1075 + cfg.LIT_WINDOW_M + 1
        assert stats["lit_m"] < 400

    def test_track_with_houses_is_dark(self):
        lamps, _ = _plan([_street(highway="track")], _row(1020.0, range(540, 880, 30)))
        assert lamps == []

    @pytest.mark.parametrize("highway", ["service", "motorway", "track", "bridleway", "path"])
    def test_lit_yes_lights_a_lane_without_houses(self, highway):
        lamps, stats = _plan([_street(highway=highway, lit="yes")], [])
        if highway in ("track", "bridleway"):
            assert lamps == []        # no lamp prefab for them
        elif highway == "path":
            # #637: a lit path gets the village lamp.
            assert lamps and all(lamp.prefab is cfg.LAMP_VILLAGE for lamp in lamps)
        else:
            assert lamps and stats["lit_by_tag"] == 1

    def test_lit_no_is_never_lit(self):
        lamps, _ = _plan([_street(lit="no")], _row(1020.0, range(540, 880, 30)))
        assert lamps == []

    def test_service_way_needs_the_tag(self):
        houses = _row(1020.0, range(540, 880, 30))
        assert _plan([_street(highway="unclassified")], houses)[0]     # the same houses light a street
        lamps, _ = _plan([_street(highway="service")], houses)
        assert lamps == []

    def test_residential_land_use_lights_a_through_road(self):
        road = _street(x0=100.0, x1=1900.0, highway="unclassified")
        area = (box(800, 900, 1200, 1100), "residential")
        lamps, stats = _plan([road], [], land_use=[area])
        assert lamps and stats["lit_by_land_use"] == 1
        assert all(800 - cfg.LAMP_SLIDE_SHARE * 36 <= lamp.x <= 1200 + 1 for lamp in lamps)

    @pytest.mark.parametrize("highway,prefab", [
        ("living_street", cfg.LAMP_VILLAGE), ("residential", cfg.LAMP_VILLAGE),
        ("unclassified", cfg.LAMP_STREET), ("tertiary", cfg.LAMP_STREET),
        ("secondary", cfg.LAMP_STREET), ("primary", cfg.LAMP_MAIN), ("trunk", cfg.LAMP_MAIN),
    ])
    def test_prefab_by_class(self, highway, prefab):
        lamps, _ = _plan([_street(highway=highway, lit="yes")], [])
        assert lamps and {lamp.prefab for lamp in lamps} == {prefab}

    def test_links_and_tunnels_are_dark(self):
        tunnel = _street(lit="yes")
        tunnel.tunnel = True
        assert _plan([tunnel], [])[0] == []
        assert _plan([_street(highway="primary_link", lit="yes")], [])[0] == []


# ---------------------------------------------------------------------------
# Where a lamp stands
# ---------------------------------------------------------------------------

class TestWhereLampsStand:
    def test_clear_of_a_junction_and_a_driveway(self):
        street = _street()
        side = LightRoad(LineString([(700.0, 1000.0), (700.0, 1200.0)]), 2.5, "residential", "", "", 2)
        drive = LightRoad(LineString([(620.0, 1000.0), (620.0, 1040.0)]), 1.5, "service", "", "", 3)
        roads = [street, side, drive]
        lamps, _ = _plan(roads, _row(1025.0, [560, 640, 760, 680]) + [_house(730, 1100), _house(730, 1150)])
        assert lamps
        for lamp in lamps:
            p = Point(lamp.x, lamp.z)
            for road in roads:
                own = road.osm_id == lamp.osm_id
                reach = road.half + (cfg.LAMP_EDGE_OFFSET_M - 0.25 if own else cfg.LAMP_JUNCTION_CLEAR_M)
                assert road.line.distance(p) >= reach - 1e-6

    def test_a_mapped_sidewalk_is_no_junction(self):
        street = _street()
        walks = [LightRoad(LineString([(480.0, z), (920.0, z)]), 1.0, "footway", "", "", 4 + k)
                 for k, z in enumerate((1005.5, 994.5))]
        free, _ = _plan([street], _row(1025.0, [560, 600, 640, 700, 760, 820]))
        lamps, _ = _plan([street] + walks, _row(1025.0, [560, 600, 640, 700, 760, 820]))
        assert free and len(lamps) == len(free)
        for walk in walks:
            assert all(walk.line.distance(Point(l.x, l.z)) >= 1.0 + cfg.LAMP_PATH_CLEAR_M - 1e-6 for l in lamps)

    def test_no_two_lamps_close(self):
        a = _street()
        b = LightRoad(LineString([(700.0, 800.0), (700.0, 1200.0)]), 3.0, "residential", "", "", 2)
        houses = _row(1020.0, [560, 600, 640, 700, 760, 820]) + [_house(720, z) for z in (850, 900, 1100, 1150)]
        lamps, _ = _plan([a, b], houses)
        pts = [(lamp.x, lamp.z) for lamp in lamps]
        for i, p in enumerate(pts):
            for q in pts[i + 1:]:
                assert math.dist(p, q) >= cfg.LAMP_MIN_GAP_M - 1e-6

    def test_a_lamp_slides_off_a_building_and_a_pole(self):
        street = _street()
        houses = _row(1020.0, [560, 600, 640, 700, 760, 820])
        free, _ = _plan([street], houses)
        target = free[len(free) // 2]
        keep = [Point(target.x, target.z).buffer(cfg.LAMP_POLE_CLEAR_M)]
        lamps, _ = _plan([street], houses, keep_out=keep)
        assert all(not keep[0].contains(Point(lamp.x, lamp.z)) for lamp in lamps)
        assert len(lamps) == len(free)

    def test_no_room_on_either_side_leaves_it_out(self):
        street = _street()
        houses = _row(1020.0, [560, 600, 640, 700, 760, 820])
        wall = [box(480, 950, 920, 999.5), box(480, 1000.5, 920, 1050)]  # both verges taken
        lamps, stats = _plan([street], houses, keep_out=wall)
        assert lamps == [] and stats["street_skipped"] > 0

    def test_inside_the_terrain(self):
        road = _street(x0=-50.0, x1=300.0, z=1.0, lit="yes")
        lamps, _ = _plan([road], [])
        for lamp in lamps:
            assert cfg.LAMP_TERRAIN_INSET_M <= lamp.x and cfg.LAMP_TERRAIN_INSET_M <= lamp.z


# ---------------------------------------------------------------------------
# Farm yard lights
# ---------------------------------------------------------------------------

FIELD = (box(300, 300, 700, 600), "farmland")


def _farm(barns=1, barn_type="outbuilding", barn_size=12.0, lm=""):
    """A farmhouse at (800, 700) and its barns to the east, a driveway from
    a road at z 600 up to the yard."""
    out = [_house(800, 700)]
    for k in range(barns):
        out.append(_house(825 + 25 * k, 705, barn_type, barn_size, lm))
    return out


ROAD = LightRoad(LineString([(500.0, 600.0), (1200.0, 600.0)]), 3.0, "tertiary", "", "", 10)
DRIVE = LightRoad(LineString([(810.0, 600.0), (810.0, 680.0)]), 1.5, "service", "", "", 11)


def _yards(buildings, land_use=(FIELD,), roads=(ROAD, DRIVE), keep_out=()):
    stats = {"farms": 0, "farms_lit": 0, "farms_no_driveway": 0, "farms_no_room": 0, "yard_lamps": 0}
    lamps = plan_yard_lights(list(roads), buildings, list(land_use), list(keep_out), BOUNDS, stats)
    return lamps, stats


class TestYardLights:
    def test_one_light_at_the_yard_end_of_the_driveway(self):
        buildings = _farm()
        lamps, stats = _yards(buildings)
        assert stats["farms"] == 1 and len(lamps) == 1
        lamp = lamps[0]
        assert lamp.kind == "yard" and lamp.prefab is cfg.LAMP_YARD
        end = Point(810.0, 680.0)
        assert end.distance(Point(lamp.x, lamp.z)) <= max(cfg.FARM_LIGHT_SEARCH_M) + 1e-6
        for b in buildings:
            assert b.poly.distance(Point(lamp.x, lamp.z)) >= cfg.FARM_LIGHT_BUILDING_CLEAR_M - 1e-6
        for road in (ROAD, DRIVE):
            assert road.line.distance(Point(lamp.x, lamp.z)) >= road.half + cfg.FARM_LIGHT_ROAD_CLEAR_M - 1e-6

    @pytest.mark.parametrize("kind", ["barn", "farm_auxiliary", "cowshed"])
    def test_farm_building_types(self, kind):
        assert _yards(_farm(barn_type=kind, barn_size=8.0))[1]["farms"] == 1

    def test_lantmateriet_farm_building(self):
        assert _yards(_farm(barn_size=8.0, lm="Ekonomibyggnad;"))[1]["farms"] == 1

    def test_a_house_and_a_shed_is_no_farm(self):
        assert _yards(_farm(barn_size=6.0)) == ([], _yards(_farm(barn_size=6.0))[1])
        assert _yards(_farm(barn_size=6.0))[1]["farms"] == 0

    def test_no_fields_no_farm(self):
        assert _yards(_farm(), land_use=())[1]["farms"] == 0

    def test_in_a_village_no_farm(self):
        village = [_house(800 + dx, 800 + dz) for dx in (-60, 0, 60) for dz in (0, 50)]
        assert _yards(_farm() + village)[1]["farms"] == 0

    def test_a_farmyard_with_a_barn_is_a_farm(self):
        yard = (box(780, 680, 900, 760), "farmyard")
        lamps, stats = _yards([_house(840, 720, "barn", 8.0)], land_use=(yard,))
        assert stats["farms"] == 1 and len(lamps) == 1

    def test_a_big_yard_gets_two(self):
        lamps, _ = _yards(_farm(barns=3))
        assert len(lamps) == 2
        assert math.dist((lamps[0].x, lamps[0].z), (lamps[1].x, lamps[1].z)) >= cfg.FARM_SECOND_LIGHT_GAP_M

    def test_no_driveway_still_lit_and_counted(self):
        lamps, stats = _yards(_farm(), roads=(ROAD,))
        assert stats["farms_no_driveway"] == 1 and len(lamps) == 1

    def test_street_lamps_and_yard_lights_keep_apart(self):
        roads = [ROAD, DRIVE]
        buildings = _farm() + [_house(x, 620) for x in (560, 600, 640, 680)]
        result = plan_lights(roads, buildings, [FIELD], [], BOUNDS)
        pts = [(lamp.x, lamp.z) for lamp in result["lamps"]]
        for i, p in enumerate(pts):
            for q in pts[i + 1:]:
                assert math.dist(p, q) >= cfg.LAMP_MIN_GAP_M - 1e-6


# ---------------------------------------------------------------------------
# Guard rails along dual carriageways
# ---------------------------------------------------------------------------

class _Flat:
    def at(self, xs, zs):
        return np.full(len(xs), 40.0)


def _cw(z, x0=200.0, x1=1800.0, oneway="yes", highway="primary", half=4.0, osm_id=1):
    return br.CarriagewayRoad(LineString([(x0, z), (x1, z)]), half, highway, oneway, osm_id)


def _pair(gap=14.0, **kw):
    """Right-hand traffic: east on the south carriageway, west on the north."""
    east = _cw(1000.0, osm_id=1, **kw)
    west = br.CarriagewayRoad(LineString([(1800.0, 1000.0 + gap), (200.0, 1000.0 + gap)]),
                              east.half, east.highway, east.oneway, 2)
    return [east, west]


def _rails(roads, others=(), **kw):
    all_roads = [(r.line, r.half, r.highway) for r in roads] + list(others)
    return br.plan_carriageway_rails(roads, _Flat(), BOUNDS, all_roads=all_roads, **kw)


def _rail_lines(result):
    return [LineString([(p[0], p[2]) for p in run.points]) for run in result["runs"]]


class TestCarriagewayRails:
    def test_outer_edges_only(self):
        roads = _pair()
        result = _rails(roads)
        lines = _rail_lines(result)
        assert len(lines) == 2 and result["stats"]["carriageways"] == 2
        zs = sorted(np.mean([c[1] for c in line.coords]) for line in lines)
        reach = 4.0 + GUARD_RAIL_EDGE_M
        assert zs[0] == pytest.approx(1000.0 - reach, abs=0.01)
        assert zs[1] == pytest.approx(1014.0 + reach, abs=0.01)
        # No median rail between the carriageways.
        median = box(200, 1000.1, 1800, 1013.9)
        assert not any(line.intersects(median) for line in lines)
        for run in result["runs"]:
            assert run.family is FAMILIES[cfg.CARRIAGEWAY_RAIL_FAMILY]
            assert run.kind == "carriageway_rail" and run.pieces

    def test_beam_faces_the_carriageway(self):
        result = _rails(_pair())
        for run in result["runs"]:
            line = LineString([(p[0], p[2]) for p in run.points])
            road_z = 1000.0 if line.coords[0][1] < 1007 else 1014.0
            (ax, az), (bx, bz) = line.coords[0], line.coords[-1]
            # #507: the road lies on the left of the laying direction (x
            # east, z north: left of +x is +z), the beam toward it
            assert (bx - ax) * (road_z - az) > 0

    @pytest.mark.parametrize("case", ["no_twin", "two_way", "same_way", "too_far", "secondary_two_way"])
    def test_no_dual_carriageway_no_rail(self, case):
        if case == "no_twin":
            roads = [_cw(1000.0)]
        elif case == "two_way":
            roads = _pair(oneway="")
        elif case == "same_way":
            roads = [_cw(1000.0, osm_id=1), _cw(1014.0, osm_id=2)]
        elif case == "too_far":
            roads = _pair(gap=cfg.CARRIAGEWAY_TWIN_MAX_M + 10)
        else:
            roads = _pair(oneway="", highway="secondary")
        assert _rails(roads)["runs"] == []

    def test_motorway_needs_no_oneway_tag(self):
        assert len(_rail_lines(_rails(_pair(oneway="", highway="motorway")))) == 2

    def test_oneway_minus_one_is_reversed(self):
        east = _cw(1000.0, osm_id=1)
        west = br.CarriagewayRoad(LineString([(200.0, 1014.0), (1800.0, 1014.0)]), 4.0, "primary", "-1", 2)
        assert len(_rail_lines(_rails([east, west]))) == 2

    def test_gap_at_a_crossing_road(self):
        roads = _pair()
        cross = (LineString([(1000.0, 800.0), (1000.0, 1200.0)]), 3.0, "tertiary")
        result = _rails(roads, others=[cross])
        lines = _rail_lines(result)
        assert len(lines) == 4 and result["stats"]["cut_by_junctions"] == 2
        gap = cross[0].buffer(3.0 + cfg.CARRIAGEWAY_JUNCTION_GAP_M - 0.01)
        assert not any(line.intersects(gap) for line in lines)

    def test_gap_at_a_slip_road(self):
        roads = _pair()
        slip = (LineString([(700.0, 985.0), (900.0, 995.4), (1000.0, 996.0)]), 2.5, "primary_link")
        lines = _rail_lines(_rails(roads, others=[slip]))
        assert not any(line.intersects(slip[0].buffer(2.5 + cfg.CARRIAGEWAY_JUNCTION_GAP_M - 0.01))
                       for line in lines)

    def test_own_pieces_and_twin_do_not_cut(self):
        # The carriageway arrives as two pieces end to end.
        a = _cw(1000.0, x0=200.0, x1=1000.0, osm_id=1)
        b = _cw(1000.0, x0=1000.0, x1=1800.0, osm_id=3)
        west = br.CarriagewayRoad(LineString([(1800.0, 1014.0), (200.0, 1014.0)]), 4.0, "primary", "yes", 2)
        result = _rails([a, b, west])
        total = sum(line.length for line in _rail_lines(result))
        assert total > 2 * 1600 - 2 * 30

    def test_gap_at_a_bridge_deck(self):
        deck = box(990, 990, 1030, 1024)
        lines = _rail_lines(_rails(_pair(), decks=[deck]))
        assert not any(line.intersects(deck.buffer(cfg.CARRIAGEWAY_DECK_GAP_M - 0.01)) for line in lines)

    def test_osm_rail_stands(self):
        osm = LineString([(400.0, 995.5), (700.0, 995.5)])
        result = _rails(_pair(), osm_rails=[osm])
        assert result["stats"]["cut_by_osm_rails"] == 1
        assert not any(line.intersects(osm.buffer(cfg.CARRIAGEWAY_OSM_RAIL_M - 0.01))
                       for line in _rail_lines(result))

    def test_short_twin_stretch_is_no_carriageway(self):
        east = _cw(1000.0)
        west = br.CarriagewayRoad(LineString([(1000.0 + cfg.CARRIAGEWAY_MIN_RUN_M - 20, 1014.0),
                                              (1000.0, 1014.0)]), 4.0, "primary", "yes", 2)
        assert _rails([east, west])["runs"] == []


# ---------------------------------------------------------------------------
# The layer, the blocks and the guide
# ---------------------------------------------------------------------------

from tests.test_barriers import BBOX, CELL, N, SIZE  # noqa: E402


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


def _generator(transformer, road_tags=None, buildings=None):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    g = np.full((N, N), 40.0, dtype=np.float32)
    g[0, 0] = 0.0
    return EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=g, road_tags=road_tags,
        building_data={"buildings": buildings or []},
    )


_LAMP = re.compile(r'^GenericEntity : "\{([0-9A-F]{16})\}([^"]+)" \{[^\n]*\n coords ([-\d.]+) ([-\d.]+) ([-\d.]+)\n'
                   r' angleY ([-\d.]+)\n\}', re.M)


class TestLayer:
    def test_road_tag_reads_every_way(self, transformer):
        gen = _generator(transformer, {1: {"lit": "yes", "oneway": "yes"}, 2: {"oneway": "yes"},
                                       3: {"lit": "no"}, 4: {"lit": "no"}})
        assert gen._road_tag({"osm_ids": [1, 2]}, "lit") == "yes"
        assert gen._road_tag({"osm_ids": [1, 2]}, "oneway") == "yes"
        assert gen._road_tag({"osm_ids": [2, 9]}, "oneway") == ""
        assert gen._road_tag({"osm_ids": [3, 4]}, "lit") == "no"
        assert gen._road_tag({"osm_ids": [3, 9]}, "lit") == ""
        assert gen._road_tag({"osm_id": 1}, "lit") == "yes"

    def test_lights_layer_writes_relative_y_lamps(self, transformer):
        gen = _generator(transformer, {7: {"lit": "yes"}})
        gen._road_lines_written = [({"osm_id": 7, "highway_type": "tertiary", "width_m": 6.0},
                                    [(400.0, 500.0), (800.0, 500.0)])]
        gen._reset_tree_state()
        layer = gen._generate_lights_layer()
        assert layer
        found = _LAMP.findall(layer)
        assert len(found) == gen.lights_block()["street_lamps"] > 5
        for guid, path, x, y, z, yaw in found:
            assert (guid, path) == (cfg.LAMP_STREET.guid, cfg.LAMP_STREET.path)
            assert float(y) == 0.0
            assert abs(abs(float(z) - 500.0) - (3.0 + cfg.LAMP_EDGE_OFFSET_M)) < 0.01
        # Trees keep off the lamps.
        x0, z0 = float(found[0][2]), float(found[0][4])
        assert any(g.contains(Point(x0, z0)) for g in gen._clear_ground)

    def test_no_lamp_no_layer(self, transformer):
        gen = _generator(transformer)
        gen._road_lines_written = [({"osm_id": 7, "highway_type": "tertiary", "width_m": 6.0},
                                    [(400.0, 500.0), (800.0, 500.0)])]
        assert gen._generate_lights_layer() is None
        assert gen.lights_block()["lamps"] == 0

    def test_failure_costs_nothing(self, transformer, monkeypatch):
        import services.street_lights as mod

        monkeypatch.setattr(mod, "plan_lights", lambda *a, **k: 1 / 0)
        gen = _generator(transformer, {7: {"lit": "yes"}})
        gen._road_lines_written = [({"osm_id": 7, "highway_type": "tertiary", "width_m": 6.0},
                                    [(400.0, 500.0), (800.0, 500.0)])]
        assert gen._generate_lights_layer() is None
        assert gen.lights_block()["failed"] is True

    def test_barriers_layer_holds_the_carriageway_rails_without_osm_barriers(self, transformer):
        gen = _generator(transformer, {1: {"oneway": "yes"}, 2: {"oneway": "yes"}})
        gen._road_lines_written = [
            ({"osm_id": 1, "highway_type": "primary", "width_m": 8.0}, [(300.0, 1000.0), (1700.0, 1000.0)]),
            ({"osm_id": 2, "highway_type": "primary", "width_m": 8.0}, [(1700.0, 1016.0), (300.0, 1016.0)]),
        ]
        layer = gen._generate_barriers_layer()
        assert layer and "dual carriageways (#467)" in layer
        block = gen.barriers_block()
        rails = block["carriageway_rails"]
        assert rails["runs"] == 2 and rails["carriageways"] == 2 and rails["length_m"] > 2500
        fam = FAMILIES[cfg.CARRIAGEWAY_RAIL_FAMILY]
        assert f'WallGeneratorEntity : "{{{fam.generator_guid}}}{fam.generator_path}"' in layer

    def test_untagged_primary_pair_gets_no_rail(self, transformer):
        gen = _generator(transformer)
        gen._road_lines_written = [
            ({"osm_id": 1, "highway_type": "primary", "width_m": 8.0}, [(300.0, 1000.0), (1700.0, 1000.0)]),
            ({"osm_id": 2, "highway_type": "primary", "width_m": 8.0}, [(1700.0, 1016.0), (300.0, 1016.0)]),
        ]
        assert gen._generate_barriers_layer() is None


class TestBlocksAndGuide:
    def test_road_tags_by_way(self):
        from services.map_generator import road_tags_by_way

        fc = {"features": [
            {"properties": {"osm_id": 1, "oneway": "yes", "lit": ""}},
            {"properties": {"osm_id": 2, "lit": "yes"}},
            {"properties": {"osm_id": 3}},
        ]}
        assert road_tags_by_way(fc) == {1: {"oneway": "yes"}, 2: {"lit": "yes"}}
        assert road_tags_by_way(None) == {}

    def test_osm_service_keeps_the_tags(self):
        from services.osm_service import _process_road_elements

        elem = {"type": "way", "id": 5, "tags": {"highway": "primary", "oneway": "yes", "lit": "yes"},
                "geometry": [{"lat": 59.0, "lon": 13.0}, {"lat": 59.001, "lon": 13.0}]}
        props = _process_road_elements([elem])[0]["properties"]
        assert props["oneway"] == "yes" and props["lit"] == "yes"

    def test_logs(self):
        from services.map_generator import carriageway_rails_log, lights_log

        assert lights_log({"lamps": 0}) is None
        msg, level = lights_log({"lamps": 5, "street_lamps": 4, "yard_lamps": 1,
                                 "stats": {"roads_lit": 2, "lit_m": 300.0, "farms_lit": 1}})
        assert level == "success" and "4 lamp(s)" in msg and "1 yard" in msg
        assert lights_log({"failed": True})[1] == "warning"
        assert carriageway_rails_log({"carriageway_rails": {"runs": 0}}) is None
        msg, level = carriageway_rails_log({"carriageway_rails": {
            "runs": 4, "pieces": 200, "length_m": 1500.0, "carriageways": 2, "cut_by_decks": 1}})
        assert level == "success" and "1500 m" in msg

    def test_barriers_block_detected_with_rails_only(self):
        from services.map_generator import barriers_block

        class Gen:
            def barriers_block(self):
                return {"runs": 2, "pieces": 100, "carriageway_rails": {"runs": 2}}

        assert barriers_block({}, Gen())["detected"] is True

        class Empty:
            def barriers_block(self):
                return {"runs": 0, "pieces": 0, "carriageway_rails": {"runs": 0}}

        assert barriers_block({}, Empty()) == {"detected": False}

    def test_manifest_and_schema(self):
        import json
        import pathlib

        from services.import_manifest import _street_lights

        assert _street_lights(None) == {"detected": False}
        assert _street_lights({"lamps": 3, "street_lamps": 2, "yard_lamps": 1})["detected"] is True
        schema = json.loads((pathlib.Path(__file__).parent.parent / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        assert "street_lights" in schema["properties"]
        assert "carriageway_rails" in schema["properties"]["barriers"]["properties"]

    def test_guide_section(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.metadata = {"street_lights": {"lamps": 5, "street_lamps": 4, "yard_lamps": 1, "stats": {
            "roads_lit": 2, "lit_m": 300.0, "farms": 2, "farms_lit": 1,
            "by_prefab": {"LampStreet_E_01_4m": 4}}}}
        text = guide._lights_section()
        assert "lights.layer" in text and "**4** street lamps" in text and "**1** yard lights" in text
        guide.metadata = {}
        assert guide._lights_section() == ""


class TestGenerateAll:
    def test_lights_layer_follows_the_layers_it_keeps_off(self, transformer, tmp_path):
        """generate_all writes lights.layer after barriers.layer, and the
        lamps keep off the fence that layer laid along the verge."""
        from services.enfusion_project_generator import EnfusionProjectGenerator

        ll = lambda x, z: transformer.local_to_wgs84(x, z)  # noqa: E731

        def ring(x, z, h=5.0):
            pts = [ll(x - h, z - h), ll(x + h, z - h), ll(x + h, z + h), ll(x - h, z + h)]
            return {"type": "Polygon", "coordinates": [[list(p) for p in pts + pts[:1]]]}

        houses = [{"osm_id": 100 + k, "building_type": "house", "center": list(ll(x, 1025.0)),
                   "enfusion_prefab": "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et",
                   "rotation_deg": 0.0, "footprint_area_m2": 100.0, "geometry": ring(x, 1025.0)}
                  for k, x in enumerate(range(540, 880, 40))]
        spline = [{"x": lon, "y": lat, "z": 0} for lon, lat in (ll(x, 1000.0) for x in range(480, 940, 20))]
        # A fence along the north verge, right where the lamps would stand.
        fence = {"type": "Feature", "properties": {"osm_id": 900, "type": "fence", "barrier": "fence", "fence_type": "", "wall": "", "material": "", "height": "", "name": ""},
                 "geometry": {"type": "LineString",
                              "coordinates": [list(ll(x, 1004.3)) for x in (600.0, 800.0)]}}
        g = np.full((N, N), 40.0, dtype=np.float32)
        g[0, 0] = 0.0
        gen = EnfusionProjectGenerator(
            map_name="T",
            metadata={"heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
                      "elevation": {"min_elevation_m": 0, "max_elevation_m": 100}},
            transformer=transformer, elevation_array=g,
            road_data={"roads": [{"osm_id": 7, "name": "", "highway_type": "residential",
                                  "surface": "asphalt", "width_m": 5.0, "is_bridge": False,
                                  "is_tunnel": False, "enfusion_prefab": "RG_Road_Asphalt_E_01_DashedLine",
                                  "spline_points": spline, "point_count": len(spline)}]},
            building_data={"buildings": houses},
            barrier_features={"type": "FeatureCollection", "features": [fence]},
        )
        files = gen.generate_all(tmp_path)
        assert "barriers.layer" in files and "lights.layer" in files
        lamps = [(float(m[2]), float(m[4])) for m in _LAMP.findall(
            (tmp_path / "Worlds" / "T_Layers" / "lights.layer").read_text(encoding="utf-8"))]
        assert len(lamps) >= 5
        runs = gen.barrier_result["runs"]
        assert runs
        rail = LineString([(600.0, 1004.3), (800.0, 1004.3)])
        # (Mutation-checked: without the barrier keep-out a lamp stands on the fence.)
        for x, z in lamps:
            assert rail.distance(Point(x, z)) >= cfg.LAMP_BARRIER_CLEAR_M - 0.05


class TestFarmsAreFoundByBoxNotBuffer:
    """What lies within reach of a farm is asked of an index, which answers
    by boxes: the group's box grown by the reach finds the same farms as its
    rounded outline did."""

    def test_the_same_farms(self, monkeypatch):
        import numpy as np

        from services import street_lights as sl

        rng = np.random.default_rng(7)
        buildings, land_use = [], []
        for _ in range(140):
            x, z = rng.uniform(100, 1900, 2)
            buildings.append(_house(x, z))
            for k in range(int(rng.integers(0, 3))):
                buildings.append(_house(x + 22 * (k + 1) + rng.uniform(-3, 3), z + rng.uniform(-6, 6),
                                        "outbuilding" if rng.random() < 0.8 else "detached", 12.0))
        for _ in range(60):
            x, z = rng.uniform(0, 1800, 2)
            land_use.append((box(x, z, x + rng.uniform(40, 200), z + rng.uniform(40, 200)),
                             "farmland" if rng.random() < 0.8 else "farmyard"))
        new = sl._farms(buildings, land_use)
        monkeypatch.setattr(sl, "_reach_box", lambda geom, reach: geom.buffer(reach))
        old = sl._farms(buildings, land_use)
        assert new == old
        assert 10 < len(new) < 140, "populated: some groups are farms and some are not"
