"""#428: the ground round a building. A lawn round a house (its own reach,
5-12 m), asphalt round a shop (10 m), a works (8 m) and a garage (4 m), a
dirt apron round a barn (3 m); nothing round a shed or a church.

Run through the real pipeline step: the real extractor picks the prefabs,
the real transformer places them, ``step_generate_surface_masks`` builds the
yards and writes the masks. Every absence is checked against a presence:
the same scene without the buildings has no lawn and keeps its forest floor.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import shapely  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from config.enfusion import SURFACE_IMPORT_ORDER, SURFACE_MATERIAL_MAP  # noqa: E402
from config.surfaces import BUILDING_BED_M, LAWN_REACH_M, YARD_EDGE_M, YARD_SURFACES  # noqa: E402
from services.building_pads import place_building  # noqa: E402
from services.building_yards import (  # noqa: E402
    building_box_ring,
    lawn_reach_m,
    yard_features,
    yard_of,
)
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.feature_extractor import extract_building_features  # noqa: E402

LAT0, LON0 = 61.110, 10.452          # south-west corner of the test terrain
BBOX = {"south": LAT0, "north": LAT0 + 0.009, "west": LON0, "east": LON0 + 0.018}
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))
CELL = 2.0
N = 512                               # faces a side: 1024 m
# #549: the gravel bed reaches BED from the walls. The masks are drawn with
# every cell an outline touches, so the bed's gravel and the hole it leaves in
# the lawn reach up to a cell and a half further (a turned box's corners).
BED = BUILDING_BED_M
LAWN_FROM = BED + 1.5 * CELL


def _ll(x, y):
    return [LON0 + x / M_PER_DEG_LON, LAT0 + y / M_PER_DEG_LAT]


def _box(cx, cy, w, d, turn_deg=0.0):
    """A w (east) x d (north) rectangle centred cx, cy metres from the
    terrain's corner, turned turn_deg anticlockwise, as a lon/lat ring."""
    t = math.radians(turn_deg)
    pts = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        ex, ey = sx * w / 2.0, sy * d / 2.0
        pts.append(_ll(cx + ex * math.cos(t) - ey * math.sin(t),
                       cy + ex * math.sin(t) + ey * math.cos(t)))
    return pts


def _poly(ring, **props):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _building(osm_id, building_type, ring):
    return _poly(ring, osm_id=osm_id, building_type=building_type, height=0, name="")


# The scene, in metres from the terrain's south-west corner.
HOUSE = (300.0, 300.0)                # turned 30 degrees, off-centre
SHOP = (600.0, 300.0)                 # a gravel road runs through its yard
BARN = (850.0, 220.0)
FOREST_HOUSE = (300.0, 600.0)         # a forest is mapped right over it
LAKE_HOUSE = (600.0, 600.0)           # a lake 3 m past its east wall
SHED = (800.0, 600.0)
GENERIC_HOUSE = (450.0, 820.0)        # building=yes, house-sized
GENERIC_SHED = (700.0, 820.0)         # building=yes, shed-sized
TRACK_HOUSE = (150.0, 158.0)          # 4 m from the dirt track along y = 150
FOREST = (240.0, 540.0, 360.0, 660.0)
LAKE_X0 = LAKE_HOUSE[0] + 8.0         # the box reaches ~5 m east of the centre
GRAVEL_Y = SHOP[1] + 14.0


def _buildings():
    features = [
        _building(1, "house", _box(*HOUSE, 12.0, 9.0, turn_deg=30.0)),
        _building(2, "commercial", _box(*SHOP, 20.0, 15.0)),
        _building(3, "barn", _box(*BARN, 24.0, 12.0)),
        _building(4, "house", _box(*FOREST_HOUSE, 12.0, 9.0)),
        _building(5, "house", _box(*LAKE_HOUSE, 10.0, 8.0)),
        _building(6, "shed", _box(*SHED, 4.0, 3.0)),
        _building(7, "yes", _box(*GENERIC_HOUSE, 11.0, 10.0)),
        _building(8, "yes", _box(*GENERIC_SHED, 4.0, 3.5)),
        _building(9, "house", _box(*TRACK_HOUSE, 10.0, 8.0)),
    ]
    return extract_building_features(_fc(*features), "SE")


def _scene(with_buildings=True):
    rx0, ry0, rx1, ry1 = FOREST
    forest = _poly([_ll(rx0, ry0), _ll(rx1, ry0), _ll(rx1, ry1), _ll(rx0, ry1), _ll(rx0, ry0)],
                   leaf_type="broadleaved")
    lx0, ly0, lx1, ly1 = LAKE_X0, LAKE_HOUSE[1] - 40.0, LAKE_X0 + 60.0, LAKE_HOUSE[1] + 40.0
    lake = _poly([_ll(lx0, ly0), _ll(lx1, ly0), _ll(lx1, ly1), _ll(lx0, ly1), _ll(lx0, ly0)],
                 water_type="lake")
    gravel = {"type": "Feature", "properties": {"highway": "service", "surface": "gravel"},
              "geometry": {"type": "LineString", "coordinates": [
                  _ll(480.0, GRAVEL_Y), _ll(980.0, GRAVEL_Y)]}}
    # A dirt track far from every building: a map has dirt and gravel enough
    # to keep the masks written (the coverage floor).
    track = {"type": "Feature", "properties": {"highway": "track", "surface": "dirt"},
             "geometry": {"type": "LineString", "coordinates": [
                 _ll(20.0, 150.0), _ll(980.0, 150.0)]}}
    osm = {"forests": _fc(forest), "water": _fc(lake), "roads": _fc(gravel, track),
           "land_use": _fc(), "buildings": _fc()}
    return osm, (_buildings() if with_buildings else {"buildings": []})


def _transformer():
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:25833")
    tr.set_terrain_size((N * CELL, N * CELL))
    return tr


def _run(out: Path, with_buildings=True):
    from services.map_generator import step_generate_surface_masks

    osm, buildings = _scene(with_buildings)
    tr = _transformer()
    result = step_generate_surface_masks(
        elevation_array=np.full((N + 1, N + 1), 50.0, dtype=np.float32),
        osm_data=osm, bbox=BBOX, target_resolution=CELL, output_dir=out,
        primary_country="SE", heightmap_dimensions=(N, N), transformer=tr,
        building_features=buildings,
    )
    masks = {
        name: np.asarray(Image.open(path), dtype=np.int32)
        for name, path in result["masks"].items() if name != "preview"
    }
    return {"result": result, "masks": masks, "buildings": buildings["buildings"], "tr": tr}


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("yards"))


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """The same ground without its buildings: the control."""
    return _run(tmp_path_factory.mktemp("bare"), with_buildings=False)


def _mask(run, name):
    return run["masks"].get(name, np.zeros((N, N), dtype=np.int32))


# Terrain-local centre of every face: x east, z north, row 0 at the north.
_COLS, _ROWS = np.meshgrid(np.arange(N), np.arange(N))
_X = (_COLS + 0.5) * CELL
_Z = (N - _ROWS - 0.5) * CELL


def _by_id(run, osm_id):
    return next(b for b in run["buildings"] if b["osm_id"] == osm_id)


def _distance_to_box(run, osm_id):
    """Every face's distance in metres to the building's placed box."""
    building = _by_id(run, osm_id)
    placed = place_building(building, run["tr"])
    box = Polygon(building_box_ring(placed, building["enfusion_prefab"]))
    return shapely.distance(box, shapely.points(_X.ravel(), _Z.ravel())).reshape(N, N)


def _local(xy):
    """Scene metres -> terrain-local (x, z), through the real transformer."""
    return _transformer().wgs84_to_local(*_ll(*xy))


def _within(centre, r):
    """Faces within r metres of a point given in scene metres."""
    cx, cz = _local(centre)
    return np.hypot(_X - cx, _Z - cz) < r


# --- the owner's numbers ------------------------------------------------------

def test_the_owners_table():
    assert LAWN_REACH_M == (5.0, 12.0)
    assert YARD_SURFACES == {
        "Building_Commercial": ("asphalt", 10.0),
        "Building_Industrial": ("asphalt", 8.0),
        "Building_Garage": ("asphalt", 4.0),
        "Building_Barn": ("dirt", 3.0),
    }
    assert SURFACE_MATERIAL_MAP["grass"].endswith("/Grass_02.emat")
    assert SURFACE_MATERIAL_MAP["lawn"].endswith("/Grass_01.emat")
    assert "lawn" in SURFACE_IMPORT_ORDER


# --- who gets what ---------------------------------------------------------------

class TestYardOf:
    def test_by_use(self):
        def kind(building_type, area=150.0, sides=(15.0, 10.0), **extra):
            return yard_of({"building_type": building_type, "osm_id": 7,
                            "footprint_bbox_m2": area, "footprint_box_m": list(sides), **extra})

        for t in ("house", "detached", "residential", "farm", "apartments"):
            surface, reach = kind(t)
            assert surface == "lawn" and LAWN_REACH_M[0] <= reach <= LAWN_REACH_M[1], t
        assert kind("commercial") == ("asphalt", 10.0)
        assert kind("retail") == ("asphalt", 10.0)
        assert kind("industrial") == ("asphalt", 8.0)
        assert kind("warehouse") == ("asphalt", 8.0)
        assert kind("garage") == ("asphalt", 4.0)
        assert kind("barn") == ("dirt", 3.0)
        for t in ("shed", "farm_auxiliary", "outbuilding", "church", "school", "public"):
            assert kind(t) is None, t

    def test_an_untagged_building_has_a_lawn_when_it_is_placed_as_a_house(self):
        def kind(building_type, area, sides):
            got = yard_of({"building_type": building_type, "osm_id": 3,
                           "footprint_bbox_m2": area, "footprint_box_m": list(sides)})
            return got[0] if got else None

        assert kind("yes", 110.0, (11.0, 10.0)) == "lawn"            # village house
        assert kind("yes", 250.0, (18.0, 14.0)) == "lawn"            # town house
        assert kind("semidetached_house", 120.0, (12.0, 10.0)) == "lawn"
        assert kind("terrace", 90.0, (10.0, 9.0)) == "lawn"
        assert kind("yes", 14.0, (4.0, 3.5)) is None                 # the shed rung
        assert kind("yes", 1000.0, (40.0, 25.0)) is None             # a hall
        assert kind("yes", 0.0, (0.0, 0.0)) is None                  # size unknown

    def test_a_shop_too_big_for_its_prefab_keeps_its_asphalt(self):
        # #397: a Lantmäteriet business far from the shop prefab's size is
        # placed from the generic ladder; its use has not changed.
        assert yard_of({"building_type": "commercial", "prefab_category": "Building_Generic",
                        "osm_id": 1, "footprint_bbox_m2": 2500.0,
                        "footprint_box_m": [50.0, 50.0]}) == ("asphalt", 10.0)

    def test_the_lawn_reach_is_each_houses_own_and_the_same_every_run(self):
        reaches = [lawn_reach_m({"osm_id": i}) for i in range(400)]
        assert reaches == [lawn_reach_m({"osm_id": i}) for i in range(400)]
        assert min(reaches) >= LAWN_REACH_M[0] and max(reaches) <= LAWN_REACH_M[1]
        assert min(reaches) < 5.5 and max(reaches) > 11.5
        assert len({round(r, 3) for r in reaches}) > 350
        # Without an id, the centre seeds it.
        a = lawn_reach_m({"osm_id": None, "center": [10.5, 61.1]})
        assert a == lawn_reach_m({"osm_id": None, "center": [10.5, 61.1]})
        assert a != lawn_reach_m({"osm_id": None, "center": [10.5, 61.2]})

    def test_a_building_the_layer_does_not_place_gets_nothing(self):
        buildings = _buildings()["buildings"]
        for b in buildings:
            b["enfusion_prefab"] = None
        assert all(not fc["features"] for fc in yard_features(buildings, _transformer()).values())


# --- the masks ------------------------------------------------------------------

def test_presence(scene, bare):
    assert "lawn" not in bare["masks"]
    # #549: a bed under the five lawn houses and the two sheds.
    assert scene["result"]["yards"] == {"lawn": 5, "asphalt": 1, "dirt": 1, "bed": 7, "clearing": 9}
    assert int((_mask(scene, "lawn") >= 250).sum()) > 400
    # The control keeps forest floor where the forest house's lawn goes.
    near = _distance_to_box(scene, 4) < LAWN_REACH_M[0] - 1.0
    assert (_mask(bare, "forest_floor")[near] >= 250).all()


def test_the_lawn_lies_round_the_house_where_it_stands(scene):
    """Registration: the turned, off-centre house's lawn is centred on the
    footprint as projected through the transformer, not on a mirrored or
    swapped position."""
    lawn = _mask(scene, "lawn")
    near_house = _within(HOUSE, 40.0)
    cols, rows = np.nonzero((lawn >= 128) & near_house)[::-1]
    assert len(cols) > 50
    centre_x = (cols.mean() + 0.5) * CELL
    centre_z = (N - rows.mean() - 0.5) * CELL
    local = _local(HOUSE)
    assert abs(centre_x - local[0]) < CELL and abs(centre_z - local[1]) < CELL
    # And on the footprint itself: the whole house stands on its gravel bed
    # (#549), with no lawn under it.
    footprint = Polygon([_transformer().wgs84_to_local(*p) for p in _box(*HOUSE, 12.0, 9.0, 30.0)])
    inside = shapely.contains_xy(footprint, _X, _Z)
    assert inside.sum() > 15
    assert (_mask(scene, "gravel")[inside] == 255).all()
    assert (lawn[inside] == 0).all()


def test_the_lawn_reaches_its_own_reach(scene):
    house = _by_id(scene, 1)
    reach = lawn_reach_m(house)
    dist = _distance_to_box(scene, 1)
    lawn = _mask(scene, "lawn")
    assert (lawn[(dist > LAWN_FROM) & (dist < reach - CELL)] >= 250).all()
    beyond = (dist > reach + YARD_EDGE_M + CELL) & _within(HOUSE, 80.0)
    assert beyond.sum() > 100 and (lawn[beyond] == 0).all()


def test_the_lawn_wins_over_a_forest_mapped_up_to_the_house(scene):
    near = _distance_to_box(scene, 4) < LAWN_REACH_M[0] - 1.0
    assert (_mask(scene, "lawn")[near & (_distance_to_box(scene, 4) > LAWN_FROM)] >= 250).all()
    assert (_mask(scene, "forest_floor")[near] == 0).all()
    # Past the lawn the forest is still there.
    far = _distance_to_box(scene, 4) > LAWN_REACH_M[1] + YARD_EDGE_M + CELL
    fx0, fz0 = _local((FOREST[0] + 25, FOREST[1] + 25))
    fx1, fz1 = _local((FOREST[2] - 25, FOREST[3] - 25))
    inside_forest = (_X > fx0) & (_X < fx1) & (_Z > fz0) & (_Z < fz1)
    assert (_mask(scene, "forest_floor")[far & inside_forest] >= 250).all()


def test_no_lawn_on_the_water(scene):
    local_x0 = _local((LAKE_X0 + 1.0, LAKE_HOUSE[1]))[0]
    lake = (_X > local_x0) & _within(LAKE_HOUSE, 20.0)
    assert lake.sum() > 20
    # #695: under the water only its gravel bed.
    assert (_mask(scene, "gravel")[lake] == 255).all()
    total = sum(_mask(scene, n) for n in scene["masks"] if n != "gravel")
    assert (total[lake] == 0).all()
    # The dry side of the house has its lawn.
    dist = _distance_to_box(scene, 5)
    dry = ((dist > LAWN_FROM) & (dist < lawn_reach_m(_by_id(scene, 5)) - CELL)
           & ~lake & (_X < local_x0 - 4.0))
    assert dry.sum() > 5 and (_mask(scene, "lawn")[dry] >= 250).all()


def test_a_road_through_a_lawn_keeps_its_surface(scene, bare):
    lawn_zone = _distance_to_box(scene, 9) < lawn_reach_m(_by_id(scene, 9)) - CELL
    # #464: a road's paint is its cover, so a narrow track is full weight
    # on few cells; what is checked is that the lawn takes none of it.
    road = (_mask(bare, "dirt") >= 128) & lawn_zone
    assert road.sum() > 10
    assert (_mask(scene, "dirt")[road] == _mask(bare, "dirt")[road]).all()
    full = (_mask(bare, "dirt") == 255) & lawn_zone
    assert full.sum() > 0 and (_mask(scene, "lawn")[full] == 0).all()
    # Beside the road, the lawn.
    assert ((_mask(scene, "lawn") >= 250) & lawn_zone).sum() > 20


def test_the_shop_yard_is_asphalt_and_its_road_stays_gravel(scene, bare):
    dist = _distance_to_box(scene, 2)
    yard = dist < 10.0 - CELL
    gravel = _mask(scene, "gravel") >= 250
    road = _mask(bare, "gravel") >= 128
    assert (road & yard).sum() > 10                         # the road crosses the yard
    # The yard takes none of the road's weight (#464: by cover, not >= 250).
    assert (_mask(scene, "gravel")[yard] == _mask(bare, "gravel")[yard]).all()
    assert (_mask(scene, "asphalt")[yard & ~gravel & (_mask(bare, "gravel") == 0)] >= 250).all()
    full = _mask(scene, "gravel") == 255
    assert (full & yard).sum() > 0 and (_mask(scene, "asphalt")[full & yard] == 0).all()
    # No gravel bed round a building with a paved yard (#549).
    around = _within(SHOP, 40.0)
    assert np.array_equal((_mask(scene, "gravel") >= 250) & around,
                          (_mask(bare, "gravel") >= 250) & around)
    assert (_mask(scene, "asphalt")[dist > 10.0 + YARD_EDGE_M + CELL] == 0).all()


def test_the_barn_has_a_dirt_apron(scene, bare):
    dist = _distance_to_box(scene, 3)
    assert (_mask(bare, "dirt")[dist < 3.0 + YARD_EDGE_M + CELL] == 0).all()
    assert (_mask(scene, "dirt")[dist < 3.0 - 0.5] >= 250).all()
    assert (_mask(scene, "dirt")[_within(BARN, 50.0) & (dist > 3.0 + YARD_EDGE_M + CELL)] == 0).all()


def test_a_shed_keeps_the_ground_it_stands_on(scene):
    for centre in (SHED, GENERIC_SHED):
        around = _within(centre, 14.0)
        for name in ("lawn", "asphalt", "dirt"):
            assert (_mask(scene, name)[around] == 0).all(), (centre, name)
    # The untagged house-sized building has its lawn, round its gravel bed.
    near = _within(GENERIC_HOUSE, 6.0)
    assert ((_mask(scene, "lawn") + _mask(scene, "gravel"))[near] >= 250).all()
    assert (_mask(scene, "lawn")[near & (_distance_to_box(scene, 7) > LAWN_FROM)] >= 250).all()


def test_every_land_pixel_sums_to_255(scene):
    total = sum(scene["masks"][n] for n in scene["masks"])
    land = total > 0
    assert land.mean() > 0.9
    assert (total[land] == 255).all()


# --- #549: the gravel bed ---------------------------------------------------------

LAWN_HOUSES = (1, 4, 5, 7, 9)
SHEDS = (6, 8)


def test_the_bed_is_the_gravel_with_no_clutter():
    """Pebbles_01, the one base-game gravel whose .emat names no
    ClutterConfig; the owner's strip of 0.5-1 m."""
    assert SURFACE_MATERIAL_MAP["gravel"].endswith("/Pebbles_01.emat")
    assert 0.5 <= BUILDING_BED_M <= 1.0


def test_every_house_and_shed_stands_on_gravel(scene, bare):
    """Presence: the box and the strip round it are gravel at full weight,
    where the control has none."""
    gravel, control = _mask(scene, "gravel"), _mask(bare, "gravel")
    for osm_id in LAWN_HOUSES + SHEDS:
        dist = _distance_to_box(scene, osm_id)
        box, strip = dist == 0.0, (dist > 0.0) & (dist <= BED)
        assert box.sum() >= 2 and (box | strip).sum() >= 6, osm_id
        # Dry ground, off the dirt track's paint (a road keeps its surface).
        dry = (sum(scene["masks"][n] for n in scene["masks"]) > 0) & (_mask(bare, "dirt") == 0)
        assert (gravel[(box | strip) & dry] == 255).all(), osm_id
        assert (control[box | strip] == 0).all(), osm_id


def test_the_lawn_starts_outside_the_bed(scene):
    lawn = _mask(scene, "lawn")
    for osm_id in LAWN_HOUSES:
        dist = _distance_to_box(scene, osm_id)
        assert (lawn[dist <= BED] == 0).all(), osm_id
        assert (lawn[(dist > LAWN_FROM) & (dist < LAWN_REACH_M[0] - CELL)
                     & (_mask(scene, "dirt") == 0)
                     & (sum(scene["masks"][n] for n in scene["masks"]) > 0)] >= 250).all(), osm_id


def test_the_bed_stops_short_of_the_lawn(scene, bare):
    """The strip is narrow: past the bed's corners no gravel of its own."""
    gravel, control = _mask(scene, "gravel"), _mask(bare, "gravel")
    for osm_id in LAWN_HOUSES + SHEDS:
        dist = _distance_to_box(scene, osm_id)
        beyond = (dist > LAWN_FROM) & (dist < 20.0)
        assert beyond.sum() > 50
        assert np.array_equal(gravel[beyond], control[beyond]), osm_id


def test_a_paved_or_dirt_yard_keeps_its_surface(scene, bare):
    """#549 leaves the shop's asphalt and the barn's dirt as they were."""
    for osm_id, name in ((2, "asphalt"), (3, "dirt")):
        # (Off the gravel road's paint, which keeps its surface.)
        box = (_distance_to_box(scene, osm_id) == 0.0) & (_mask(bare, "gravel") == 0)
        assert box.sum() > 20
        assert (_mask(scene, name)[box] >= 250).all(), osm_id
        assert (_mask(scene, "gravel")[box] == 0).all(), osm_id


def test_the_bed_polygons_hold_the_box():
    buildings = [b for b in _buildings()["buildings"] if b.get("enfusion_prefab")]
    tr = _transformer()
    beds = yard_features(buildings, tr)["bed"]["features"]
    assert len(beds) == 7
    ox, oz = tr._origin
    by_id = {b["osm_id"]: b for b in buildings}
    for f in beds:
        building = by_id[f["properties"]["osm_id"]]
        placed = place_building(building, tr)
        box = Polygon([(x + ox, z + oz) for x, z in building_box_ring(placed, building["enfusion_prefab"])])
        bed = shapely.geometry.shape(f["geometry"])
        assert bed.contains(box)
        assert bed.area == pytest.approx(
            box.buffer(BUILDING_BED_M, join_style="mitre").area, rel=1e-6)


# --- #549: a bed never costs a road its paint (the block merge) ---------------------

def _block(**surfaces):
    """One 32 x 32 block of uint8 masks; each value a (max, rows) pair or an
    array. The grass fills the rest."""
    out = {}
    for name, value in surfaces.items():
        if isinstance(value, np.ndarray):
            out[name] = value.astype(np.uint8)
            continue
        level, rows = value
        m = np.zeros((32, 32), dtype=np.uint8)
        m[rows] = level
        out[name] = m
    out["grass"] = np.full((32, 32), 255, dtype=np.uint8)
    return out


def _merge(masks, bed):
    from services.surface_mask_generator import auto_merge_violations, check_block_saturation

    sat = check_block_saturation(masks)
    assert sat["violations"] == 1                       # presence: over the limit
    merged = {}
    auto_merge_violations(masks, default_surface="grass", saturation=sat, merged=merged, bed=bed)
    return merged


BED_ROWS = slice(10, 14)


def _bed():
    bed = np.zeros((32, 32), dtype=bool)
    bed[BED_ROWS] = True
    return bed


def _crowded(asphalt=40, meadow=200, gravel_off_bed=0):
    gravel = np.zeros((32, 32), dtype=np.uint8)
    gravel[BED_ROWS] = 255
    gravel[30] = gravel_off_bed
    return _block(asphalt=(asphalt, slice(0, 1)), meadow=(meadow, slice(2, 4)),
                  crop=(255, slice(4, 7)), pine_floor=(255, slice(7, 9)), gravel=gravel)


def test_without_a_bed_the_weakest_road_edge_goes():
    """The control: the old rule takes the faint asphalt edge."""
    masks = _crowded()
    assert _merge(masks, bed=None) == {"asphalt": 1}
    assert masks["asphalt"].max() == 0


def test_a_bed_takes_itself_out_before_a_road_or_a_field():
    masks = _crowded()
    assert _merge(masks, bed=_bed()) == {"gravel": 1}
    assert masks["asphalt"].max() == 40 and masks["crop"].max() == 255


def test_a_faint_fringe_goes_before_the_bed():
    masks = _crowded(meadow=30)
    assert _merge(masks, bed=_bed()) == {"meadow": 1}
    assert masks["asphalt"].max() == 40 and masks["gravel"][BED_ROWS].min() == 255


def test_a_gravel_road_beside_a_bed_is_never_taken():
    """The block's gravel is a road as well as a bed: neither goes, nor the
    asphalt; the weakest land cover does."""
    masks = _crowded(gravel_off_bed=255)
    assert _merge(masks, bed=_bed()) == {"meadow": 1}
    assert masks["asphalt"].max() == 40 and masks["gravel"][30].min() == 255


def test_the_mask_step_hands_the_beds_to_the_merge(tmp_path, monkeypatch):
    """Wiring: with the limit forced down, every merge call gets the beds."""
    import services.surface_mask_generator as smg

    calls = []
    real = smg.auto_merge_violations

    def spy(masks, *args, **kwargs):
        calls.append(kwargs.get("bed"))
        return real(masks, *args, **kwargs)

    monkeypatch.setattr(smg, "auto_merge_violations", spy)
    monkeypatch.setattr(smg, "MAX_SURFACES_PER_BLOCK", 2)
    _run(tmp_path)
    assert calls and all(b is not None and b.any() for b in calls)
