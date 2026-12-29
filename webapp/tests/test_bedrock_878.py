"""Bedrock on cliffs and in outcrops (#878).

A rock wall over a lake (Falkaberget on the Garphyttan map) had the height but
no rock: forest floor was painted over it, the shore rule took the rock off
its foot, a full block lost it to the merge, and Lantmäteriet's Berg i dagen
never reached the masks. Each rule is tested on a wall in a forest, with the
road, the carved pond and the road ditch beside it as controls.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.surfaces import (  # noqa: E402
    BERG_I_DAGEN_ROCK_CLASS,
    CLIFF_BLOCK_MIN_FACES,
    EXPOSED_ROCK_KEPT,
    EXPOSED_ROCK_SHARE,
)
from services import surface_mask_generator as smg  # noqa: E402
from services.natural_walls import natural_wall_slope, natural_walls_step  # noqa: E402

N = 256
CELL = 2.0
X0, Y0 = 500_000.0, 6_600_000.0
BOUNDS = (X0, Y0, X0 + N * CELL, Y0 + N * CELL)
WALL = np.s_[40:216, 121:127]          # the steep faces of ``_wall`` (row 0 north)


def _box(c0, r0, c1, r1, props):
    """Columns and rows of the mask as a polygon in projected metres."""
    xs = [X0 + c * CELL for c in (c0, c1, c1, c0, c0)]
    ys = [Y0 + (N - r) * CELL for r in (r0, r0, r1, r1, r0)]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [list(map(list, zip(xs, ys)))]}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _wall(width: int = 8, height_m: float = 24.0) -> np.ndarray:
    """Ground at 100 m west of column 120, rising ``height_m`` over ``width``
    vertices to a plateau, all the way north to south."""
    x = np.arange(N + 1, dtype=np.float64)
    return np.tile(100.0 + height_m * np.clip((x - 120.0) / width, 0.0, 1.0), (N + 1, 1))


FOREST = _box(0, 0, N, N, {"type": "forest", "leaf_type": "needleleaved"})
LAKE = _box(60, 30, 120, 226, {"natural": "water", "water_type": "lake"})


@pytest.fixture(autouse=True)
def _one_even_stand(monkeypatch):
    """No clear-felled or young stand (#769) on the ground these tests read."""
    from services import forest_stand_ground

    monkeypatch.setattr(forest_stand_ground, "grass_stand_grid", lambda *a, **k: None)


def _masks(out, elevation, walls="source", **osm):
    osm.setdefault("forests", _fc(FOREST))
    osm.setdefault("roads", _fc())
    extra = osm.pop("extra", {})
    if isinstance(walls, str):
        walls = natural_wall_slope(elevation, CELL)
    out.mkdir(exist_ok=True)
    result = smg.generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BOUNDS, cell_size_m=CELL, output_dir=out,
        country_code="SE", heightmap_dimensions=(N, N), centre_lat=59.3,
        grass_variety=False, natural_walls=walls, **extra,
    )
    masks = {n: np.array(Image.open(p)) for n, p in result["masks"].items() if n != "preview"}
    empty = np.zeros((N, N), dtype=np.uint8)
    return SimpleNamespace(result=result, get=lambda n: masks.get(n, empty))


# --- the natural walls of the source elevation ---------------------------------

def test_a_wall_is_natural_and_a_pond_bank_is_not():
    walls = natural_wall_slope(_wall(), CELL)
    assert walls.shape == (N, N) and walls.dtype == np.uint8
    assert (walls[WALL] >= 50).all()
    assert not walls[:, :100].any() and not walls[:, 160:].any()
    # A dug pond: a 45 degree bank, 4 m deep.
    pond = np.full((N + 1, N + 1), 50.0)
    pond[100:140, 100:140] = 46.0
    pond[99:141, 99] = pond[99:141, 140] = 48.0
    pond[99, 99:141] = pond[140, 99:141] = 48.0
    steep = smg.generate_slope_mask(pond[:-1, :-1], CELL)
    assert (steep >= 35).any()                          # the control: it is steep
    assert not natural_wall_slope(pond, CELL).any()


def test_the_strips_give_the_whole_rasters_walls(monkeypatch):
    from services.utils import tiles

    rng = np.random.default_rng(1)
    ground = _wall() + rng.normal(0, 0.4, (N + 1, N + 1))
    whole = natural_wall_slope(ground, CELL)
    assert whole.any()
    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", 1)
    np.testing.assert_array_equal(natural_wall_slope(ground, CELL), whole)


def test_a_hole_in_the_source_is_no_wall_and_a_failure_is_none():
    ground = _wall()
    ground[10:20, 10:20] = np.nan
    assert not natural_wall_slope(ground, CELL)[:35, :35].any()
    assert natural_walls_step(None, CELL) is None


# --- 1. rock wins its ground ----------------------------------------------------

def test_a_wall_in_a_forest_is_rock(tmp_path):
    m = _masks(tmp_path, _wall())
    assert m.get("rock")[WALL].min() >= 230
    assert m.get("pine_floor")[WALL].max() <= 25
    assert m.get("pine_floor")[:, 20:100].min() >= 250           # the forest beside it
    assert not m.get("rock")[:, 20:100].any()


def test_a_narrow_wall_keeps_its_weight_through_the_blur(tmp_path):
    m = _masks(tmp_path, _wall(width=3, height_m=10.0))
    rock = m.get("rock")[60:200]
    assert (rock[:, 118:126].max(axis=1) >= 250).all()
    assert ((rock >= 200).sum(axis=1) >= 3).all()


def test_the_road_wins_over_the_rock(tmp_path):
    line = [[X0, Y0 + 256.0], [X0 + N * CELL, Y0 + 256.0]]
    road = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": line},
            "properties": {"highway": "secondary", "surface": "asphalt", "osm_id": 1}}
    m = _masks(tmp_path, _wall(), roads=_fc(road))
    assert m.get("asphalt")[127:129, 121:127].min() >= 250
    assert m.get("rock")[127:129, 121:127].max() <= 5
    assert m.get("rock")[WALL][:60].min() >= 230                 # the wall north of it


def test_what_the_pipeline_made_steep_wins_nothing(tmp_path):
    """A plot cut into flat forest is steep in the heightmap and flat in the
    source: its walls share the ground with the forest floor as before."""
    m = _masks(tmp_path, _wall(), walls=np.zeros((N, N), dtype=np.uint8))
    assert m.get("pine_floor")[WALL].min() > 100
    assert m.get("rock")[WALL].max() < 150


@pytest.mark.parametrize("cover", ["heath", "wetland"])
def test_mapped_bare_rock_wins_over_other_land_cover(tmp_path, cover):
    """OSM natural=bare_rock, on flat ground, anywhere in the world."""
    rock = _box(60, 60, 120, 120, {"type": "bare_rock"})
    over = _box(40, 40, 140, 140, {"type": "heath"} if cover == "heath"
                else {"natural": "wetland", "water_type": "wetland", "wetland": "bog"})
    osm = {"forests": _fc(over)} if cover == "heath" else {"forests": _fc(), "water": _fc(over)}
    m = _masks(tmp_path, np.full((N + 1, N + 1), 50.0), land_use=_fc(rock), **osm)
    assert m.get(cover)[45:55, 45:135].max() > 100                # populated
    assert m.get("rock")[70:110, 70:110].min() >= 250


# --- 2. the block merge ---------------------------------------------------------

def _full_block(rock_faces: int):
    """A block with six surfaces; the rock is the weakest of them."""
    masks = {n: np.zeros((32, 32), dtype=np.uint8) for n in
             ("grass", "pine_floor", "gravel", "sand", "dirt", "rock")}
    masks["grass"][0:10] = 255
    masks["pine_floor"][10:20] = 255
    masks["sand"][20:22] = 255
    masks["gravel"][22:26] = 255
    masks["dirt"][26:32] = 255
    cliff = np.zeros((32, 32), dtype=bool)
    cliff.ravel()[640 - rock_faces:640] = True           # in the pine floor
    masks["rock"][cliff] = 200
    masks["pine_floor"][cliff] = 55
    return masks, cliff


def test_the_merge_keeps_the_rock_of_a_cliff():
    masks, cliff = _full_block(40)
    smg.auto_merge_violations(masks)
    assert not masks["rock"].any()                       # the control: without the cliff
    masks, cliff = _full_block(40)
    smg.auto_merge_violations(masks, cliff=cliff)
    assert (masks["rock"][cliff] == 200).all()
    assert masks["gravel"].any() and masks["dirt"].any()
    assert not masks["sand"].any()                       # the least paint of the rest


def test_a_few_steep_faces_are_no_cliff():
    masks, cliff = _full_block(CLIFF_BLOCK_MIN_FACES - 1)
    smg.auto_merge_violations(masks, cliff=cliff)
    assert not masks["rock"].any()


def test_no_road_goes_for_a_cliff():
    """Only roads beside the rock: the rock goes."""
    masks = {n: np.zeros((32, 32), dtype=np.uint8) for n in
             ("grass", "asphalt", "gravel", "dirt", "concrete", "rock")}
    for i, name in enumerate(masks):
        masks[name][i * 5:i * 5 + 5] = 255 if name != "dirt" else 120
    smg.auto_merge_violations(masks, cliff=masks["rock"] > 0)
    assert not masks["rock"].any()
    assert all(masks[n].any() for n in ("asphalt", "gravel", "dirt"))


def test_a_road_weaker_than_the_rock_is_not_taken_out():
    """Too few faces for a cliff, but stronger than the road beside them."""
    masks, cliff = _full_block(5)
    masks["rock"][cliff] = 255
    masks["dirt"][masks["dirt"] > 0] = 120
    smg.auto_merge_violations(masks, cliff=cliff)
    assert masks["dirt"].any() and not masks["rock"].any()


def test_much_rock_does_not_go_for_a_faint_road():
    """Rock above the treeline is no cliff here, but it is the ground."""
    masks, cliff = _full_block(0)
    masks["pine_floor"][10:20] = 0
    masks["rock"][10:20] = 255
    masks["pine_floor"][30:32], masks["dirt"][30:32] = 255, 0
    masks["dirt"][masks["dirt"] > 0] = 30
    smg.auto_merge_violations(masks, cliff=cliff)
    assert (masks["rock"][10:20] == 255).all() and not masks["dirt"].any()


def test_a_building_keeps_its_bed_when_the_cliff_brings_a_sixth_surface():
    """On Ugglarp a block lost the bed of its houses, the row crop was spared."""
    masks, cliff = _full_block(40)
    bed = masks["gravel"] > 0
    smg.auto_merge_violations(masks, cliff=cliff, bed=bed)
    assert masks["gravel"].any() and masks["dirt"].any() and masks["rock"].any()
    assert not masks["sand"].any()
    # Too small to be a cliff: the rock goes, not the bed.
    masks, cliff = _full_block(5)
    masks["rock"][cliff] = 255
    smg.auto_merge_violations(masks, cliff=cliff, bed=bed)
    assert masks["gravel"].any() and not masks["rock"].any()


def test_a_shortfall_does_not_become_rock():
    """The surface the merge took out of a cliff's block leaves its ground to
    the forest, not to the strongest surface when that is the rock."""
    masks = {n: np.zeros((32, 32), dtype=np.uint8) for n in ("grass", "pine_floor", "rock")}
    masks["rock"][:4] = 255
    masks["rock"][4] = 40
    masks["pine_floor"][4] = 100
    masks["pine_floor"][5:20] = 200                      # rows 20-31 lost all
    smg.fill_unpainted(masks)
    assert (masks["rock"][4:] <= 40).all()
    assert (sum(m.astype(int) for m in masks.values()) == 255).all()


def test_faint_rock_leaves_its_block():
    masks = {n: np.zeros((32, 64), dtype=np.uint8) for n in ("grass", "rock")}
    masks["rock"][:, :32], masks["rock"][:, 32:40] = 4, 90
    assert smg.faint_rock_gives_way(masks) == 1
    assert not masks["rock"][:, :32].any() and (masks["rock"][:, 32:40] == 90).all()


# --- 3. the shore under a natural wall ------------------------------------------

def test_the_wall_is_rock_down_to_the_lake(tmp_path):
    """The foot of the wall lies within the shore rule's four faces (#411)."""
    ground = _wall()
    foot = np.s_[60:196, 121:123]
    assert smg.carved_water_banks(_fc(LAKE), BOUNDS, N, N, CELL)[foot].all()
    without = _masks(tmp_path / "a", ground, walls=None, water=_fc(LAKE))
    assert without.get("rock")[foot].max() < 200         # the control: judged by the heightmap
    m = _masks(tmp_path / "b", ground, water=_fc(LAKE))
    assert m.get("rock")[foot].min() >= 230


def test_a_pond_dug_into_flat_ground_has_no_rock(tmp_path):
    """#411 with the source at hand: the carved bank stays off the rock."""
    from services.heightmap_generator import flatten_water_in_heightmap

    source = np.full((N + 1, N + 1), 50.0)
    mask = np.zeros((N + 1, N + 1), dtype=np.uint8)
    mask[100:131, 100:131] = 1
    source[mask > 0] = 48.5
    carved = flatten_water_in_heightmap(
        source.copy(), mask, transition_px=3, pixel_size_m=CELL, max_depth_m=8.0,
        shore_slope_m_per_m=0.5)
    assert (smg.generate_slope_mask(carved[:-1, :-1], CELL) >= 25).any()
    pond = _box(100, 100, 130, 130, {"natural": "water", "water_type": "pond"})
    m = _masks(tmp_path, carved, walls=natural_wall_slope(source, CELL), water=_fc(pond),
               forests=_fc())
    assert not (m.get("rock") > 10).any()


def test_a_road_bed_on_a_wall_is_still_not_rock(tmp_path):
    """#434: what the road bed moved is earthwork, also on a natural wall."""
    moved = np.zeros((N + 1, N + 1), dtype=bool)
    moved[100:110] = True
    m = _masks(tmp_path, _wall(), extra={"road_bed_reshaped": moved})
    assert m.get("rock")[103:106, 121:127].max() < 60
    assert m.get("rock")[60:90, 121:127].min() >= 230


def test_walls_of_another_shape_are_not_used(tmp_path):
    m = _masks(tmp_path, _wall(), walls=np.zeros((9, 9), dtype=np.uint8))
    assert m.get("rock")[WALL].min() >= 230              # judged by the heightmap


def test_the_heightmap_step_reads_the_walls_before_it_carves():
    import inspect

    from services import heightmap_generator as hg

    text = inspect.getsource(hg.generate_heightmap)
    read = text.index("natural_walls_step(elevation")
    assert text.index("warp_dem_to_terrain(") < read
    assert read < text.index("flatten_roads_in_heightmap(") < text.index("carve_sea_bathymetry(")


# --- 4. mapped bedrock from any source ------------------------------------------

def _hills() -> np.ndarray:
    """Low knolls, nowhere steep enough for the slope rule."""
    y, x = np.mgrid[0:N + 1, 0:N + 1]
    return 100.0 + 2.0 * np.sin(x / 6.0) * np.sin(y / 6.0)


def _exposed(rock_class, *box_):
    return _fc(_box(*box_, {"rock_class": rock_class}))


@pytest.mark.parametrize("rock_class", ["outcrops", "shallow", "thin_cover"])
def test_a_class_paints_its_share_on_the_knolls(tmp_path, rock_class):
    ground = _hills()
    inside = np.s_[40:200, 40:200]
    bare = _masks(tmp_path / "a", ground)
    assert not bare.get("rock").any()                    # the control: no cliff here
    m = _masks(tmp_path / "b", ground, exposed_rock=_exposed(rock_class, 40, 40, 200, 200))
    rock = m.get("rock")
    assert (rock[inside] >= 128).mean() == pytest.approx(EXPOSED_ROCK_SHARE[rock_class], abs=0.05)
    assert not rock[:38].any() and not rock[:, 202:].any()          # registered
    high = ground[:-1, :-1][inside]
    assert high[rock[inside] >= 128].mean() > high.mean() + 0.3     # on the knolls
    assert m.result["exposed_rock"][rock_class]["mapped_ha"] == pytest.approx(10.24, rel=0.02)


def test_an_exposed_outline_is_all_rock(tmp_path):
    m = _masks(tmp_path, _hills(), exposed_rock=_exposed("exposed", 60, 60, 160, 160))
    assert m.get("rock")[70:150, 70:150].min() >= 250


def test_no_patch_in_the_water_the_field_or_the_road_bed(tmp_path):
    lake = _box(40, 40, 90, 200, {"natural": "water", "water_type": "lake"})
    field = _box(150, 40, 200, 200, {"type": "farmland"})
    moved = np.zeros((N + 1, N + 1), dtype=bool)
    moved[100:110, 90:150] = True
    m = _masks(tmp_path, _hills(), exposed_rock=_exposed("outcrops", 40, 40, 200, 200),
               water=_fc(lake), land_use=_fc(field), forests=_fc(),
               extra={"road_bed_reshaped": moved})
    rock = m.get("rock")
    assert (rock[120:190, 100:145] >= 128).mean() > 0.3
    assert not rock[42:198, 42:88].any() and not rock[60:180, 160:195].any()
    assert not rock[102:107, 100:140].any()


@pytest.mark.parametrize("rock_class", ["outcrops", "thin_cover"])
def test_no_patch_on_a_wetland_a_garden_or_beside_a_house(tmp_path, rock_class):
    everywhere = _exposed(rock_class, 20, 20, 236, 236)
    control = _masks(tmp_path / "a", _hills(), exposed_rock=everywhere, forests=_fc()).get("rock")
    bog = _box(30, 30, 90, 200, {"natural": "wetland", "water_type": "wetland", "wetland": "bog"})
    garden = _box(130, 30, 230, 100, {})
    # A row of houses on ground that was rock.
    houses = [_box(c, 150, c + 6, 156, {"building": "house"}) for c in range(120, 220, 12)]
    m = _masks(tmp_path / "b", _hills(), exposed_rock=everywhere, forests=_fc(), water=_fc(bog),
               buildings=_fc(*houses), yards={"lawn": _fc(garden)})
    rock = m.get("rock")
    for ground in (np.s_[32:198, 32:88], np.s_[32:98, 132:228], np.s_[147:159, 118:220]):
        assert control[ground].max() >= 200              # populated without them
        assert rock[ground].max() < 30
    assert (rock[170:230, 100:230] >= 128).any()


def _shared(rock_patch, rock_ground, full):
    names = ("yard_asphalt", "yard_dirt", "bed", "site_gravel", "site_sand", "river_bank")
    r = {n: np.zeros((32, 32), dtype=np.float32) for n in smg._SHARING + names}
    r.update({n: np.zeros((32, 32), dtype=bool)
              for n in ("water", "merge_bed", "river_bed", "bed_binary", "crest")})
    r["pine"][:] = 1.0
    if full:
        for i, n in enumerate(("sand", "gravel", "dirt")):
            r[n][i] = 1.0
            r["pine"][i] = 0.0
    r["rock_patch"] = np.full((32, 32), rock_patch, dtype=np.float32)
    r["rock_ground"] = np.full((32, 32), rock_ground, dtype=np.float32)
    r["rock"] = r["rock_ground"].copy()
    return smg.share_the_ground(r, False)[0]


def test_a_weak_class_gives_way_in_a_full_block_and_a_cliff_does_not():
    # Grass counts as present: pine, sand, gravel, dirt and grass are five.
    assert (_shared(1.0, 0.0, full=False)["rock"] == 1.0).all()
    got = _shared(1.0, 0.0, full=True)
    assert not got["rock"].any() and not got["cliff_cells"].any()
    got = _shared(0.0, 1.0, full=True)
    assert (got["rock"][5:] == 1.0).all() and got["cliff_cells"][5:].all()
    assert (got["gravel"][1] == 1.0).all()               # the road keeps its own


def test_the_rock_shared_in_tiles_is_the_whole_maps(monkeypatch):
    """However the map is cut into tiles, the same bits (#739)."""
    from services.utils import tiles
    from tests.test_mask_tiles_exact import _copy, _scene

    scene = _scene(3)
    h, w = scene["water"].shape
    rng = np.random.default_rng(8)
    scene["rock_ground"] = np.where(rng.random((h, w)) < 0.1, rng.random((h, w)), 0).astype("f4")
    scene["rock_patch"] = np.where(rng.random((h, w)) < 0.2, rng.random((h, w)), 0).astype("f4")
    scene["rock"] = np.maximum(scene["rock"], scene["rock_ground"]).astype(scene["rock"].dtype)
    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", 1 << 40)
    whole, _ = smg.share_the_ground(_copy(scene), True)
    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", 1)
    cut, _ = smg.share_the_ground(_copy(scene), True)
    assert whole["cliff_cells"].any() and set(cut) == set(whole)
    assert smg._tile_shape(smg.BLOCK_FACE_SIZE, 100)[0] < h
    for name in whole:
        np.testing.assert_array_equal(cut[name], whole[name], err_msg=name)


def test_the_classes_are_whole():
    assert set(EXPOSED_ROCK_KEPT) <= set(EXPOSED_ROCK_SHARE)
    assert BERG_I_DAGEN_ROCK_CLASS in EXPOSED_ROCK_KEPT
    assert all(0.0 < share <= 1.0 for share in EXPOSED_ROCK_SHARE.values())


class _Terrain:
    crs = "EPSG:3006"
    terrain_bounds_projected = BOUNDS
    _use_pyproj = True


def test_berg_i_dagen_reaches_the_masks_where_it_lies(tmp_path, monkeypatch):
    """From the operator's polygon in SWEREF 99 TM to the feature the masks
    rasterise, through the terrain's own metres."""
    from shapely.geometry import box, shape

    from services import map_generator as mg, user_geodata

    rock = box(X0 + 100, Y0 + 300, X0 + 160, Y0 + 340)
    monkeypatch.setattr(user_geodata, "load_blockig", lambda codes, bbox: user_geodata.BlockigResult(
        "ok", source="mark_sverige.gpkg", bare_rock=[rock]))
    result, local = asyncio.run(mg.step_load_blockig(["SE"], _Terrain()))
    assert result.status == "ok" and local[0].bounds == (100.0, 300.0, 160.0, 340.0)
    made = mg.exposed_rock_features([(BERG_I_DAGEN_ROCK_CLASS, local)], BOUNDS)
    (feature,) = made["features"]
    assert shape(feature["geometry"]).equals(rock)
    m = _masks(tmp_path, _hills(), exposed_rock=made)
    ys, xs = np.nonzero(m.get("rock") >= 128)
    assert len(ys) > 100
    assert xs.min() >= 50 and xs.max() <= 80             # 100-160 m east
    assert ys.min() >= N - 171 and ys.max() <= N - 150   # 300-340 m north


def test_the_pipeline_hands_the_masks_the_rock_whatever_the_stones_do():
    """Read before the masks, and not under the rock-group switch."""
    import inspect

    from services import map_generator as mg

    text = inspect.getsource(mg)
    load = text.index("await step_load_blockig(")
    masks = text.index("exposed_rock=[(BERG_I_DAGEN_ROCK_CLASS, bare_rock_terrain)]")
    assert load < masks < text.index("blockig_meta = note_blockig(")
    assert 'natural_walls=heightmap_result.pop("_natural_walls", None)' in text


@pytest.mark.parametrize("codes,status", [(["NO"], "not_sweden"), (["SE"], "off"), (None, "not_sweden")])
def test_no_file_is_no_failure(codes, status, monkeypatch):
    from services import map_generator as mg

    monkeypatch.delenv("USER_GEODATA_DIR", raising=False)
    result, local = asyncio.run(mg.step_load_blockig(codes, _Terrain()))
    assert result.status == status and local == []
    assert mg.exposed_rock_features([("outcrops", local)], BOUNDS)["features"] == []


def test_a_failing_outcrop_step_still_paints_the_cliffs(tmp_path, monkeypatch):
    from services import exposed_rock

    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(exposed_rock, "outcrops_by_class", broken)
    m = _masks(tmp_path, _wall(), exposed_rock=_exposed("outcrops", 0, 0, 100, 100))
    assert m.get("rock")[WALL].min() >= 230
    assert not m.get("rock")[:, :100].any()
