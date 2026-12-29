"""Step 4 of the surface masks runs a tile at a time (``in_tiles``,
``share_the_ground``, ``vary_the_grass``). The masks are those of the
whole-map statements it replaced, to the last bit, whatever the tile.

The whole-map statements are kept here as the reference, as they stood in
``_generate_surface_masks`` before; every comparison is of bytes and dtype,
on rasters that have what each rule needs (asserted first).
"""

from __future__ import annotations

import numpy as np
import pytest

from services import surface_mask_generator as smg
from services.utils import tiles

SHARING = (
    "rock", "forest", "pine", "asphalt", "gravel", "crop", "dirt", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop", "lawn",
)
FLOATS = SHARING + ("yard_asphalt", "yard_dirt", "bed", "site_gravel", "site_sand", "river_bank")
# Tile budgets (tiles.STRIP_TEMP_BYTES): 32 x 32 px tiles, a few hundred px
# wide, and the shipped one (one tile for these small rasters).
BUDGETS = [4096, 2_000_000, 12 * 1024 * 1024]


def _same_bits(got: np.ndarray, want: np.ndarray, what: str = "") -> None:
    assert got.dtype == want.dtype, f"{what}: {got.dtype} is not {want.dtype}"
    assert got.shape == want.shape, what
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes(), what


# --- populated rasters -------------------------------------------------------

def _blocky(rng, shape, share, cell=32, shift=(0, 0)):
    """True in about ``share`` of the ``cell`` px squares, the grid shifted."""
    h, w = shape
    grid = rng.random((h // cell + 3, w // cell + 3)) < share
    big = np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)
    return big[shift[0]:shift[0] + h, shift[1]:shift[1] + w]


def _scene(seed, shape=(210, 333), float64=(), without=()):
    """The rasters step 4 starts from. ``without`` names the optional
    paints the scene does not have; ``float64`` the masks of that dtype."""
    rng = np.random.default_rng(seed)
    h, w = shape

    def cover(share, cell=32, full=0.3):
        where = _blocky(rng, shape, share, cell, (int(rng.integers(0, cell)), int(rng.integers(0, cell))))
        values = rng.random(shape).astype(np.float32)
        values[rng.random(shape) < full] = 1.0
        values[rng.random(shape) < 0.1] = 0.0
        return np.where(where, values, np.float32(0.0))

    r = {name: cover(0.22) for name in SHARING}
    # Roads and yards are narrow.
    for name in ("asphalt", "gravel", "dirt"):
        r[name] = cover(0.12, cell=5, full=0.6)
    r["yard_asphalt"] = cover(0.1, cell=9)
    r["yard_dirt"] = cover(0.1, cell=9)
    r["lawn"] = cover(0.12, cell=11)
    r["bed"] = cover(0.08, cell=6, full=1.0)
    r["site_gravel"] = cover(0.08, cell=13)
    r["site_sand"] = cover(0.08, cell=13)
    r["river_bank"] = cover(0.3, cell=17, full=0.0) * np.float32(0.6)
    r["water"] = _blocky(rng, shape, 0.1, 23, (3, 7))
    r["river_bed"] = _blocky(rng, shape, 0.05, 7, (1, 2))
    r["bed_binary"] = (r["bed"] > 0) | r["river_bed"]
    r["merge_bed"] = r["bed_binary"] & ~r["river_bed"]
    r["crest"] = _blocky(rng, shape, 0.03, 5, (2, 2))
    r["corridor"] = cover(0.3, cell=19, full=0.7)
    r["heather"] = _blocky(rng, shape, 0.4, 9, (4, 1))
    for name in without:
        if name == "corridor":
            del r["corridor"], r["heather"]
        elif name == "site_gravel_on_water":
            r["site_gravel"] = np.where(r["water"], r["site_gravel"], np.float32(0.0))
        else:
            r[name] = np.zeros(shape, dtype=r[name].dtype)
    for name in float64:
        r[name] = r[name].astype(np.float64)
    return r


def _copy(r):
    return {name: array.copy() for name, array in r.items()}


# --- the whole-map statements, as they were ---------------------------------

def _normalise_whole(covers, water):
    """normalize_with_grass on the whole stack at once."""
    stack = np.stack(covers, axis=-1)
    total = stack.sum(axis=-1)
    over = total > 1.0
    if np.any(over):
        safe_total = np.maximum(total, 1e-10)
        scale = np.where(over, 1.0 / safe_total, 1.0)
        stack *= scale[..., np.newaxis]
        total = stack.sum(axis=-1)
    grass = np.clip(1.0 - total, 0.0, 1.0)
    grass[water] = 0
    return [np.ascontiguousarray(stack[..., i]) for i in range(stack.shape[-1])], grass


def _whole_map_step4(r, has_river_paint):
    """Step 4 of ``_generate_surface_masks`` from the water to the grass,
    statement for statement as it was before ``share_the_ground``."""
    def spill(array):
        return array

    (rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
     dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
     wetland_float, row_crop_float, lawn_float) = (r[name] for name in SHARING)
    yard_asphalt_float, yard_dirt_float, bed_float = r["yard_asphalt"], r["yard_dirt"], r["bed"]
    site_gravel_float, site_sand_float = r["site_gravel"], r["site_sand"]
    river_bank_float = r["river_bank"]
    water_mask_bool, merge_bed_binary = r["water"], r["merge_bed"]
    river_bed_binary, bed_binary, crest_faces = r["river_bed"], r["bed_binary"], r["crest"]
    h, w = water_mask_bool.shape
    out = {}

    for cover in (
        rock_float, forest_float, pine_float, asphalt_float, gravel_float,
        crop_float, dirt_float, sand_float, water_edge_float,
        heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
        lawn_float, yard_asphalt_float, yard_dirt_float, bed_float,
        site_gravel_float, site_sand_float,
    ):
        cover[water_mask_bool] = 0
    bed_float[water_mask_bool] = 1.0

    yard_asphalt_float *= 1.0 - np.maximum(gravel_float, dirt_float)
    yard_dirt_float *= 1.0 - np.maximum(asphalt_float, gravel_float)
    asphalt_float = spill(np.maximum(asphalt_float, yard_asphalt_float))
    dirt_float = spill(np.maximum(dirt_float, yard_dirt_float))
    bed_float *= 1.0 - np.maximum(asphalt_float, dirt_float)
    gravel_float = spill(np.maximum(gravel_float, bed_float))
    bed_cells = (bed_float > 0.0) & merge_bed_binary & ~water_mask_bool
    wet_bed_cells = river_bed_binary | water_mask_bool
    out["site_gravel_any"] = bool(site_gravel_float.any())
    if site_gravel_float.any():
        site_gravel_float *= 1.0 - np.maximum(asphalt_float, dirt_float)
        gravel_float = spill(np.maximum(gravel_float, site_gravel_float))
    if crest_faces.any():
        gravel_float = spill(np.maximum(gravel_float, crest_faces.astype(np.float32)))

    out["river_bank_any"] = bool(river_bank_float.any())
    if river_bank_float.any():
        river_bank_float[water_mask_bool] = 0.0
        bank_room = smg._room_in_blocks([
            rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
            dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
            wetland_float, row_crop_float, lawn_float, np.ones((h, w), dtype=np.float32),
        ], [(river_bank_float, np.maximum(meadow_float, wetland_float))])[0]
        out["bank_room"] = bank_room
        river_bank_float = river_bank_float * bank_room
        meadow_float = spill(np.maximum(meadow_float, river_bank_float))
        del bank_room

    if "corridor" in r:
        corridor_float, heather = r["corridor"], r["heather"]
        floor = spill(np.clip(forest_float + pine_float, 0.0, 1.0))
        wants = [spill(corridor_float * ~heather), spill(corridor_float * heather)]
        room = smg._room_in_blocks([
            rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
            dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
            wetland_float, row_crop_float, lawn_float, np.ones((h, w), dtype=np.float32),
        ], [(wants[0] * floor, meadow_float), (wants[1] * floor, heath_float)])
        out["corridor_room"] = room
        share_meadow = spill(wants[0] * room[0] + wants[1] * ~room[1] * room[0])
        share_heath = spill(wants[1] * room[1])
        painted = spill(share_meadow + share_heath)
        to_meadow = spill(share_meadow * floor)
        to_heath = spill(share_heath * floor)
        forest_float *= 1.0 - painted
        pine_float *= 1.0 - painted
        meadow_float = spill(np.clip(meadow_float + to_meadow, 0.0, 1.0))
        heath_float = spill(np.clip(heath_float + to_heath, 0.0, 1.0))
        out["to_meadow"], out["to_heath"] = to_meadow, to_heath
        out["to_meadow_sum"] = float(to_meadow.sum())
        out["to_heath_sum"] = float(to_heath.sum())
        out["kept_sum"] = float(((corridor_float - painted).clip(min=0.0) * floor).sum())

    road_cover = np.maximum(np.maximum(asphalt_float, gravel_float), dirt_float)
    under_road = spill(1.0 - road_cover)
    road_cover = None
    for cover in (
        rock_float, forest_float, pine_float, crop_float, sand_float, water_edge_float,
        heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
        lawn_float,
    ):
        cover *= under_road

    out["lawn_any"] = bool(lawn_float.any())
    if lawn_float.any():
        under_lawn = 1.0 - lawn_float
        for cover in (
            rock_float, forest_float, pine_float, crop_float, sand_float, water_edge_float,
            heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
        ):
            cover *= under_lawn
        del under_lawn

    out["site_sand_any"] = bool(site_sand_float.any())
    if site_sand_float.any():
        site_sand_float *= under_road
        under_sand = 1.0 - site_sand_float
        for cover in (
            rock_float, forest_float, pine_float, crop_float, water_edge_float,
            heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
            lawn_float,
        ):
            cover *= under_sand
        del under_sand
        sand_float = spill(np.maximum(sand_float, site_sand_float))

    out["over_one"] = float((np.stack([
        rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
        dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
        wetland_float, row_crop_float, lawn_float,
    ]).sum(axis=0) > 1.0).mean())
    normalised, grass_float = _normalise_whole([
        rock_float, forest_float, pine_float, asphalt_float,
        gravel_float, crop_float, dirt_float, sand_float, water_edge_float,
        heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
        lawn_float,
    ], water_mask_bool)

    out["rasters"] = dict(zip(SHARING, normalised))
    out["rasters"].update(
        grass=grass_float, bed_cells=bed_cells, wet_bed_cells=wet_bed_cells,
        yard_asphalt=yard_asphalt_float, yard_dirt=yard_dirt_float, bed=bed_float,
        site_gravel=site_gravel_float, site_sand=site_sand_float, river_bank=river_bank_float,
    )
    out["fringe_cells"] = int(((bed_float >= 0.5) & ~bed_binary).sum()) if has_river_paint else 0
    out["grass_cells"] = int((river_bank_float >= 0.5).sum())
    return out


# --- step 4, from the water to the grass --------------------------------------

EVERY_PAINT = ()
NO_OPTIONAL = ("site_gravel", "site_sand", "river_bank", "corridor", "crest", "lawn")


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("without,float64", [
    (EVERY_PAINT, ()),
    (EVERY_PAINT, ("rock",)),                       # a float64 elevation's rock
    (EVERY_PAINT, ("yard_asphalt", "meadow", "site_sand", "corridor")),
    (NO_OPTIONAL, ()),
    (("site_sand", "corridor"), ("rock",)),
    (("river_bank", "site_gravel", "crest"), ()),
    (("lawn", "site_gravel_on_water"), ()),
])
def test_the_ground_shared_in_tiles_is_the_whole_maps(seed, budget, without, float64, monkeypatch):
    scene = _scene(seed, without=without, float64=float64)
    has_river_paint = "river_bank" not in without
    want = _whole_map_step4(_copy(scene), has_river_paint)

    # Populated control: every rule has something to do, and the block rule
    # gives room in some blocks and not in others.
    assert scene["water"].mean() > 0.03 and want["over_one"] > 0.02
    assert want["site_gravel_any"] == ("site_gravel" not in without
                                       and "site_gravel_on_water" not in without)
    assert want["site_sand_any"] == ("site_sand" not in without)
    assert want["river_bank_any"] == ("river_bank" not in without)
    assert want["lawn_any"] == ("lawn" not in without)
    assert scene["crest"].any() == ("crest" not in without)
    if want["river_bank_any"]:
        assert want["bank_room"].any() and not want["bank_room"].all()
        assert want["grass_cells"] > 0 and want["fringe_cells"] > 0
    if "corridor" not in without:
        for room in want["corridor_room"]:
            assert room.any() and not room.all()
        assert want["to_meadow_sum"] > 0 and want["to_heath_sum"] > 0 and want["kept_sum"] > 0
    assert want["rasters"]["bed_cells"].any() and want["rasters"]["grass"].any()

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    got, counts = smg.share_the_ground(_copy(scene), has_river_paint)

    for name, array in want["rasters"].items():
        _same_bits(got[name], array, name)
    assert counts == {"fringe_cells": want["fringe_cells"], "grass_cells": want["grass_cells"]}
    if "corridor" not in without:
        _same_bits(got["to_meadow"], want["to_meadow"], "to_meadow")
        _same_bits(got["to_heath"], want["to_heath"], "to_heath")
        # The figures are float sums over the whole map: the same rasters,
        # added in the same order.
        assert float(got["to_meadow"].sum()) == want["to_meadow_sum"]
        assert float(got["to_heath"].sum()) == want["to_heath_sum"]
        assert float(got["corridor_kept"].sum()) == want["kept_sum"]
    else:
        assert "to_meadow" not in got


def test_a_real_sized_tile_grid_is_the_whole_maps(monkeypatch):
    """The shipped tile (32 rows, whole blocks wide) on a raster of several
    tiles each way, its edges not on a block."""
    scene = _scene(7, shape=(150, 2600), float64=("rock",))
    want = _whole_map_step4(_copy(scene), True)
    assert smg._tile_shape(smg.BLOCK_FACE_SIZE, len(SHARING) * 8) == (32, 2048)
    got, counts = smg.share_the_ground(_copy(scene), True)
    for name, array in want["rasters"].items():
        _same_bits(got[name], array, name)
    assert counts["grass_cells"] == want["grass_cells"] > 0


def test_a_site_only_on_water_is_no_site():
    """``.any()`` was asked after the water was cleared: a gravel site that
    lies wholly in a lake is none."""
    scene = _scene(1, without=("site_gravel_on_water",))
    assert scene["site_gravel"].any(), "populated control: the site is there"
    _, found = smg.in_tiles(
        {name: scene[name] for name in ("water", "site_gravel", "site_sand", "river_bank")},
        [smg._optional_paints],
        tally=("site_gravel_tiles", "site_sand_tiles", "river_bank_tiles"),
    )
    assert found["site_gravel_tiles"] == 0
    assert found["site_sand_tiles"] > 0 and found["river_bank_tiles"] > 0


# --- step 4, the grass varied by place ---------------------------------------

def _whole_map_variety(r, grass_variety, patch_weight):
    """The #449 statements of ``_generate_surface_masks`` as they were
    before ``vary_the_grass``."""
    def spill(array):
        return array

    (rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
     dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
     wetland_float, row_crop_float, lawn_float) = (r[name] for name in SHARING)
    grass_float, dry, tall_field = r["grass"], r["dry"], r["tall_field"]
    kept_short, water_mask_bool = r["kept_short"], r["water"]
    verge_zone, carved_banks = r["verge_zone"], r["carved_banks"]
    variety = {"dry_slope_px": 0, "tall_field_px": 0, "patch_px": 0}
    out = {}

    varied = ~kept_short & ~water_mask_bool & ~verge_zone
    if not grass_variety:
        varied[:] = False
    dry[~varied | carved_banks] = 0.0
    tall_field[water_mask_bool | verge_zone] = 0.0
    patches = spill(patch_weight(grass_float, varied))
    present = [
        rock_float, forest_float, pine_float, asphalt_float, gravel_float, crop_float,
        dirt_float, sand_float, water_edge_float, heath_float, fell_float, meadow_float,
        wetland_float, row_crop_float, lawn_float, np.ones_like(grass_float),
    ]
    out["roomed"] = bool(dry.any() or patches.any() or tall_field.any())
    if dry.any() or patches.any() or tall_field.any():
        dry_room, field_room, patch_room = smg._room_in_blocks(present, [
            (grass_float * dry, fell_float),
            (grass_float * (1.0 - dry) * tall_field, fell_float),
            (grass_float * (1.0 - dry) * patches, meadow_float),
        ])
        out["rooms"] = (dry_room, field_room, patch_room)
        dry *= dry_room
        tall_field *= field_room
        patches = spill(patch_weight(grass_float * (1.0 - dry), varied, room=patch_room))
    take = grass_float * dry
    fell_float = spill(fell_float + take)
    grass_float = spill(grass_float - take)
    variety["dry_slope_px"] = int((take >= 0.5).sum())
    take = grass_float * tall_field
    fell_float = spill(fell_float + take)
    grass_float = spill(grass_float - take)
    variety["tall_field_px"] = int((take >= 0.5).sum())
    take = grass_float * patches
    meadow_float = spill(meadow_float + take)
    grass_float = spill(grass_float - take)
    variety["patch_px"] = int((take >= 0.5).sum())

    out["rasters"] = dict(fell=fell_float, meadow=meadow_float, grass=grass_float)
    out["variety"] = variety
    return out


def _variety_scene(seed, shape=(210, 333), float64=(), bare=False):
    """Step 4's masks after ``share_the_ground``, and what the grass
    variety reads besides."""
    rng = np.random.default_rng(seed + 100)
    scene = _scene(seed, shape=shape, without=("corridor",), float64=float64)
    # Open country: the grass must be most of many blocks for a patch.
    for name in ("crop", "row_crop", "heath", "wetland", "sand", "water_edge", "rock"):
        scene[name] *= _blocky(rng, shape, 0.35, 64, (5, 9))
    ground, _ = smg.share_the_ground(scene, True)
    r = {name: ground[name] for name in SHARING + ("grass", "water")}
    slope = _blocky(rng, shape, 0.3, 21, (2, 5))
    r["dry"] = np.where(slope, rng.random(shape), 0.0).astype(np.float32)
    parcels = _blocky(rng, shape, 0.2, 27, (8, 3))
    r["tall_field"] = np.where(parcels, np.clip(rng.random(shape) * 2, 0, 1), 0.0).astype(np.float32)
    r["kept_short"] = _blocky(rng, shape, 0.15, 30, (1, 1))
    r["verge_zone"] = _blocky(rng, shape, 0.1, 6, (0, 3))
    r["carved_banks"] = _blocky(rng, shape, 0.05, 8, (3, 0))
    # Blocks with room for one surface more and no fell in them: the dry
    # slope takes the room, and the ley parcel in the same block gets none.
    for block in ((64, 64), (128, 32), (160, 288)):
        here = (slice(block[0], block[0] + 32), slice(block[1], block[1] + 32))
        for name in SHARING:
            r[name][here] = 0.1 if name in ("rock", "forest", "asphalt") else 0.0
        r["grass"][here] = 0.7
        r["dry"][here], r["tall_field"][here] = 0.5, 0.8
        for name in ("water", "kept_short", "verge_zone", "carved_banks"):
            r[name][here] = False
    if bare:
        r["dry"][:] = 0.0
        r["tall_field"][:] = 0.0
    return r


def _patch_weight(shape):
    from services.grass_variety import grass_patch_weight

    h, w = shape
    bounds = (500_000.0, 6_500_000.0, 500_000.0 + 2.0 * w, 6_500_000.0 + 2.0 * h)
    calls = []

    def patch_weight(open_grass, eligible, room=None):
        calls.append(room is not None)
        return grass_patch_weight(open_grass, eligible, bounds, 2.0, room=room)

    return patch_weight, calls


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("float64", [(), ("rock",)])
def test_the_grass_varied_in_tiles_is_the_whole_maps(seed, budget, float64, monkeypatch):
    scene = _variety_scene(seed, float64=float64)
    patch_weight, _ = _patch_weight(scene["water"].shape)
    want = _whole_map_variety(_copy(scene), True, patch_weight)

    # Populated control: every variety takes ground, and every one of them
    # is refused in some blocks and has room in others.
    assert want["roomed"]
    for room in want["rooms"]:
        assert room.any() and not room.all()
    dry_room, field_room, patch_room = want["rooms"]
    assert (dry_room & ~field_room & (scene["tall_field"] > 0)).any(), "the dry slope took the last room"
    assert (field_room & ~patch_room).any() and (field_room & patch_room).any()
    assert all(px > 0 for px in want["variety"].values()), want["variety"]

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    patch_weight, calls = _patch_weight(scene["water"].shape)
    got, counts = smg.vary_the_grass(_copy(scene), True, patch_weight)
    assert calls == [False, True], "the patches are cut twice, the second time over the room"
    assert counts == want["variety"]
    for name, array in want["rasters"].items():
        _same_bits(got[name], array, name)


@pytest.mark.parametrize("budget", BUDGETS[:2])
@pytest.mark.parametrize("grass_variety,bare,roomed", [
    (False, False, True),      # switched off: the ley parcels still take theirs
    (True, True, True),        # only the patches
    (False, True, False),      # nothing at all: no block is asked for room
])
def test_less_than_every_variety(budget, grass_variety, bare, roomed, monkeypatch):
    scene = _variety_scene(2, bare=bare)
    patch_weight, _ = _patch_weight(scene["water"].shape)
    want = _whole_map_variety(_copy(scene), grass_variety, patch_weight)
    assert want["roomed"] == roomed, "populated control"

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    patch_weight, calls = _patch_weight(scene["water"].shape)
    got, counts = smg.vary_the_grass(_copy(scene), grass_variety, patch_weight)
    assert calls == ([False, True] if roomed else [False])
    assert counts == want["variety"]
    for name, array in want["rasters"].items():
        _same_bits(got[name], array, name)
    px = counts
    assert (px["dry_slope_px"] > 0) == (grass_variety and not bare)
    assert (px["tall_field_px"] > 0) == (not bare)
    assert (px["patch_px"] > 0) == grass_variety


# --- in_tiles ----------------------------------------------------------------

def _statements(tile):
    tile.a *= 1.0 - np.maximum(tile.b, tile.c)          # in place
    tile.b = np.maximum(tile.b, tile.a)                  # bound, same dtype
    tile.c = tile.c + tile.wide                          # bound, another dtype
    tile.half = tile.b * 0.5                             # the tile's own
    tile.d = tile.half + tile.c                          # a new raster
    tile.a[tile.mask] = 0
    tile.cells = int((tile.d > 0.5).sum())


@pytest.mark.parametrize("budget", BUDGETS)
def test_in_tiles_is_the_whole_map_statements(budget, monkeypatch):
    rng = np.random.default_rng(3)
    shape = (97, 205)
    r = {name: rng.random(shape).astype(np.float32) for name in "abc"}
    r["wide"] = rng.random(shape)
    r["mask"] = rng.random(shape) < 0.3
    a, b, c = (r[name].copy() for name in "abc")
    a *= 1.0 - np.maximum(b, c)
    b = np.maximum(b, a)
    c = c + r["wide"]
    d = b * 0.5 + c
    a[r["mask"]] = 0

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    before = dict(r)
    got, counts = smg.in_tiles(r, [_statements], new=("d",), tally=("cells",))
    for name, want in (("a", a), ("b", b), ("c", c), ("d", d)):
        _same_bits(got[name], want, name)
    assert counts == {"cells": int((d > 0.5).sum())} and counts["cells"] > 0
    assert "half" not in got
    # A name bound to its raster's dtype is written into that raster; a
    # value of another dtype gets a raster of its own.
    assert got["a"] is before["a"] and got["b"] is before["b"]
    assert got["c"] is not before["c"] and got["c"].dtype == np.float64


def test_rasters_that_share_memory_are_worked_whole(monkeypatch):
    """Two names for one array: an in-place statement through one shows
    through the other, a bound name leaves the other as it was. The
    whole-map statements did that; a tile pass that wrote a bound name into
    the shared raster would not."""
    rng = np.random.default_rng(5)
    shape = (70, 90)
    one = rng.random(shape).astype(np.float32)
    other = rng.random(shape).astype(np.float32)

    def steps(tile):
        tile.x *= 0.5                       # x and y are one raster
        tile.x = np.maximum(tile.x, tile.z)
        tile.z = tile.y + 1.0

    x = y = one.copy()
    z = other.copy()
    x *= 0.5
    x = np.maximum(x, z)
    z = y + 1.0

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", 4096)
    shared = one.copy()
    got, _ = smg.in_tiles({"x": shared, "y": shared, "z": other.copy()}, [steps])
    _same_bits(got["x"], x, "x")
    _same_bits(got["y"], y, "y")
    _same_bits(got["z"], z, "z")
    assert not np.array_equal(got["x"], got["y"]), "populated control"


def test_a_tile_is_whole_blocks(monkeypatch):
    for budget in (1, 4096, 500_000, 12 * 1024 * 1024, 1 << 30):
        monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
        for block in (1, 32):
            for bytes_per_pixel in (1, 8, 120):
                rows, cols = smg._tile_shape(block, bytes_per_pixel)
                assert rows >= block and cols >= block
                assert rows % block == 0 and cols % block == 0
                assert rows * cols <= max(block * block, smg.TILE_PIXELS)


def test_a_new_float_raster_is_parked_like_a_spilled_one(tmp_path):
    spill = smg.RasterSpill(tmp_path / ".spill", True)
    try:
        r = {"a": np.ones((40, 50), dtype=np.float32), "m": np.ones((40, 50), dtype=bool)}

        def steps(tile):
            tile.b = tile.a * 2.0
            tile.n = ~tile.m

        got, _ = smg.in_tiles(r, [steps], new=("b", "n"), spill=spill)
        assert isinstance(got["b"], np.memmap) and (got["b"] == 2.0).all()
        assert not isinstance(got["n"], np.memmap) and not got["n"].any()
        again = spill(got["b"])
        assert again is got["b"], "a parked raster is not parked twice"
        del got, again
    finally:
        spill.close()


# --- the preview picture -----------------------------------------------------

def _whole_map_preview(mask_arrays, water_mask_bool):
    """Step 9 of ``_generate_surface_masks`` as it was before
    ``surface_preview``: every blend over the whole map at once."""
    h, w = water_mask_bool.shape
    preview = np.zeros((h, w, 3), dtype=np.uint8)
    # Green channel = grass + forest blend
    preview[:, :, 1] = np.clip(
        mask_arrays["grass"].astype(np.int16)
        + mask_arrays["forest_floor"].astype(np.int16) * 0.3
        + mask_arrays["pine_floor"].astype(np.int16) * 0.2
        + mask_arrays["meadow"].astype(np.int16) * 0.8
        + mask_arrays["wetland"].astype(np.int16) * 0.5
        + mask_arrays["fell"].astype(np.int16) * 0.6
        + mask_arrays["heath"].astype(np.int16) * 0.3,
        0, 255,
    ).astype(np.uint8)
    # Red channel = rock + dirt + gravel blend
    preview[:, :, 0] = np.clip(
        mask_arrays["rock"].astype(np.int16) * 0.5
        + mask_arrays["heath"].astype(np.int16) * 0.5
        + mask_arrays["dirt"].astype(np.int16) * 0.4
        + mask_arrays["gravel"].astype(np.int16) * 0.3,
        0, 255,
    ).astype(np.uint8)
    # Blue channel = asphalt + water_edge blend
    preview[:, :, 2] = np.clip(
        mask_arrays["asphalt"].astype(np.int16)
        + mask_arrays["water_edge"].astype(np.int16) * 0.5
        + mask_arrays["wetland"].astype(np.int16) * 0.4
        + mask_arrays["heath"].astype(np.int16) * 0.4,
        0, 255,
    ).astype(np.uint8)
    # Sand/seabed overlay (warm yellow-brown)
    sand_mask = mask_arrays["sand"] > 30
    preview[sand_mask] = np.clip(
        preview[sand_mask].astype(np.int16) * 0.3
        + np.array([180, 160, 80], dtype=np.int16) * 0.7,
        0, 255,
    ).astype(np.uint8)
    # Deep water overlay
    preview[water_mask_bool] = [30, 30, 200]
    return preview


@pytest.mark.parametrize("budget", [600, 40_000, 12 * 1024 * 1024])
def test_the_preview_in_strips_is_the_whole_maps(budget, monkeypatch):
    rng = np.random.default_rng(7)
    shape = (157, 203)
    masks = {}
    for name in smg.PREVIEW_MASKS + ("crop", "lawn", "concrete"):
        there = _blocky(rng, shape, 0.4, 23, (int(rng.integers(0, 23)), 5))
        masks[name] = np.where(there, rng.integers(0, 256, shape), 0).astype(np.uint8)
    water = _blocky(rng, shape, 0.15, 40, (9, 9))
    want = _whole_map_preview(masks, water)

    # Populated control: a blend that runs over 255 and is cut there, sand on
    # land and under water, and every channel with something in it.
    green = (masks["grass"].astype(np.int16) + masks["meadow"].astype(np.int16) * 0.8)
    assert (green > 255).any()
    sand = masks["sand"] > 30
    assert (sand & ~water).any() and (sand & water).any() and (~sand & ~water).any()
    assert all(want[..., c].any() for c in range(3))
    assert len({tuple(p) for p in want[sand & ~water][:200]}) > 20

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    rows = tiles.strip_rows(shape[1], 64)
    assert (rows < shape[0]) == (budget < 12 * 1024 * 1024), "more strips than one"
    got = smg.surface_preview(masks, water)
    _same_bits(got, want, "preview")


# --- step 3, the statements between the distance transforms ------------------

def _step3_scene(seed, shape=(130, 301), elevation_dtype=np.float32):
    rng = np.random.default_rng(seed + 300)
    r = {}
    ramp = np.linspace(350.0, 1100.0, shape[1])[np.newaxis, :] + rng.random(shape) * 40.0
    r["elevation"] = ramp.astype(elevation_dtype)
    r["slope"] = (rng.random(shape) * 70.0).astype(np.float32)
    for i, name in enumerate(("heath", "fell", "meadow", "wetland")):
        there = _blocky(rng, shape, 0.4, 19 + 4 * i, (i, 2 * i))
        r[name] = np.where(there, np.clip(rng.random(shape) * 1.5, 0, 1), 0.0).astype(np.float32)
    r["carved_banks"] = _blocky(rng, shape, 0.2, 11, (3, 7))
    r["forest"] = np.clip(rng.random(shape) * 1.4, 0, 1).astype(np.float32)
    r["pine"] = np.clip(rng.random(shape) * 1.4 - 0.2, 0, 1).astype(np.float32)
    r["verge_keep"] = rng.choice(np.array([0.0, 0.5, 1.0], dtype=np.float32), shape, p=[0.1, 0.1, 0.8])
    return r


def _whole_map_step3(r, treeline):
    """The statements of step 3 as ``_generate_surface_masks`` had them
    before they ran in tiles, up to the blur of the rock."""
    elevation, slope, carved_banks, verge_keep = r["elevation"], r["slope"], r["carved_banks"], r["verge_keep"]
    heath_float, fell_float, meadow_float, wetland_float = r["heath"], r["fell"], r["meadow"], r["wetland"]

    treeline_mask = np.clip((elevation - treeline) / 200.0, 0.0, 1.0)
    for cover in (heath_float, fell_float, meadow_float):
        cover *= 1.0 - wetland_float
    cover_claim = np.maximum.reduce([heath_float, fell_float, meadow_float, wetland_float])

    rock = smg.slope_ramp_mask(slope, start_deg=25.0, full_deg=40.0)
    rock[carved_banks] = 0.0
    rock = np.maximum(rock, treeline_mask * (1.0 - cover_claim))

    forest = r["forest"]
    forest *= (1.0 - treeline_mask)
    forest *= verge_keep
    pine = r["pine"]
    pine *= (1.0 - treeline_mask)
    pine *= verge_keep
    return dict(
        treeline=treeline_mask, heath=heath_float, fell=fell_float, meadow=meadow_float,
        rock=rock, forest=forest, pine=pine, cover_claim=cover_claim,
    )


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("elevation_dtype", [np.float32, np.float64])
def test_step_3_in_tiles_is_the_whole_maps(seed, budget, elevation_dtype, monkeypatch):
    scene = _step3_scene(seed, elevation_dtype=elevation_dtype)
    treeline = 700
    before = _copy(scene)
    want = _whole_map_step3(_copy(scene), treeline)

    # Populated control: ground below, on and above the treeline's ramp; land
    # cover that gave way to a bog; rock from the slope, from the treeline,
    # and none on a carved bank below it; a forest thinned by both rules.
    t = want["treeline"]
    assert (t == 0).any() and (t == 1).any() and ((t > 0) & (t < 1)).any()
    assert t.dtype == elevation_dtype
    for name in ("heath", "fell", "meadow"):
        assert ((want[name] < before[name]) & (want[name] > 0)).any()
    ramp = smg.slope_ramp_mask(before["slope"], start_deg=25.0, full_deg=40.0)
    assert (want["rock"] > ramp).any() and ((want["rock"] == ramp) & (ramp > 0)).any()
    assert ((want["rock"] == 0) & before["carved_banks"] & (ramp > 0)).any()
    assert ((want["cover_claim"] > 0) & (t > 0)).any()
    assert ((before["verge_keep"] == 0.5) & (t > 0) & (t < 1) & (want["forest"] > 0)).any()

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    r = _copy(scene)
    treeline_mask = smg.in_tiles(
        {name: r[name] for name in ("elevation", "heath", "fell", "meadow", "wetland")},
        [smg._above_the_treeline, smg._covers_yield_to_the_wetland],
        new=("treeline",),
        flags={"treeline_m": treeline},
    )[0]["treeline"]
    rock = smg.in_tiles(
        {**{name: r[name] for name in ("slope", "carved_banks", "heath", "fell", "meadow", "wetland")},
         "treeline": treeline_mask},
        [smg._rock_before_the_blur],
        new=("rock", "wall"),
    )[0]["rock"]
    for name in ("forest", "pine"):
        smg.in_tiles(
            {"floor": r[name], "treeline": treeline_mask, "verge_keep": r["verge_keep"]},
            [smg._floor_below_the_treeline],
        )
    _same_bits(treeline_mask, want["treeline"], "treeline")
    _same_bits(rock, want["rock"], "rock")
    for name in ("heath", "fell", "meadow", "forest", "pine"):
        _same_bits(r[name], want[name], name)
    for name in ("elevation", "slope", "wetland", "carved_banks", "verge_keep"):
        _same_bits(r[name], before[name], name)


# --- the soft edge's ramp ----------------------------------------------------

def _whole_map_soft_edge(binary_mask, transition_px):
    """``soft_edge_mask`` as it was: the ramp over the whole map at once."""
    from services.utils.parallel import parallel_edt

    if transition_px <= 0:
        return binary_mask.astype(np.float32)
    bool_mask = binary_mask.astype(bool)
    if not np.any(bool_mask):
        return np.zeros_like(binary_mask, dtype=np.float32)
    if np.all(bool_mask):
        return np.ones_like(binary_mask, dtype=np.float32)
    pad = int(np.ceil(transition_px)) + 1
    padded = np.pad(bool_mask, pad, mode="edge")
    inner_dist = parallel_edt(padded)[pad:-pad, pad:-pad]
    soft = np.clip(inner_dist / transition_px, 0.0, 1.0)
    return soft


@pytest.mark.parametrize("budget", [300, 30_000, 12 * 1024 * 1024])
@pytest.mark.parametrize("transition_px", [1, 5, 10, 2.5, np.float64(4.0), np.float32(3.0)])
def test_the_soft_edge_in_strips_is_the_whole_maps(budget, transition_px, monkeypatch):
    rng = np.random.default_rng(11)
    shape = (97, 131)
    mask = _blocky(rng, shape, 0.5, 29, (4, 13))
    mask[:, :3] = True          # an area that runs off the map's side
    want = _whole_map_soft_edge(mask, transition_px)
    # Populated control: outside, on the ramp, and deep inside.
    assert (want == 0).any() and (want == 1).any()
    assert ((want > 0) & (want < 1)).any() == (transition_px > 1), "a ramp wider than a cell has steps"
    assert want[:, 0].all(), "no ramp from the map's edge (#202)"
    assert want.dtype == (np.float64 if isinstance(transition_px, np.float64) else np.float32)

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    assert (tiles.strip_rows(shape[1], 8) < shape[0]) == (budget < 12 * 1024 * 1024)
    _same_bits(smg.soft_edge_mask(mask, transition_px), want, "soft edge")
    # uint8 in, as the callers that rasterise to 0/255 give it.
    _same_bits(
        smg.soft_edge_mask(mask.astype(np.uint8) * 255, transition_px),
        _whole_map_soft_edge(mask.astype(np.uint8) * 255, transition_px), "uint8",
    )


# --- the slope ---------------------------------------------------------------

def _whole_map_slope(elevation, cell_size_m=2.0):
    """``generate_slope_mask`` as it was: every step over the whole map."""
    dy, dx = np.gradient(elevation, cell_size_m)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_deg = np.degrees(slope_rad)
    return slope_deg


@pytest.mark.parametrize("rows_per_strip", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("shape", [(61, 83), (2, 40), (3, 2), (64, 64)])
def test_the_slope_in_strips_is_the_whole_maps(shape, dtype, rows_per_strip, monkeypatch):
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    elevation = (40.0 * np.sin(xx / 9.0) * np.cos(yy / 6.0) + rng.random(shape) * 3.0).astype(dtype)
    for cell_size_m in (2.0, 1.0, 5):
        want = _whole_map_slope(elevation, cell_size_m)
        # Populated control: gentle and steep ground, and no two rows alike.
        assert len({row.tobytes() for row in want}) == shape[0]
        if min(shape) > 3:
            assert want.min() < 15.0 and want.max() > 45.0
        assert want.dtype == (np.float32 if dtype is np.float32 else np.float64)

        monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", rows_per_strip * shape[1] * 48)
        assert tiles.strip_rows(shape[1], 48) == rows_per_strip
        _same_bits(smg.generate_slope_mask(elevation, cell_size_m), want, "slope")


def test_the_slope_of_a_single_row_is_refused_as_before():
    with pytest.raises(ValueError):
        _whole_map_slope(np.zeros((1, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        smg.generate_slope_mask(np.zeros((1, 8), dtype=np.float32))


# --- counting, block maxima and the saved files ------------------------------

def _uint8_masks(seed, shape=(100, 150)):
    rng = np.random.default_rng(seed)
    names = ("grass", "forest_floor", "asphalt", "rock", "sand", "gravel", "crop", "lawn")
    masks = {}
    for i, name in enumerate(names):
        there = _blocky(rng, shape, 0.5, 13 + 5 * i, (i, 3 * i))
        masks[name] = np.where(there, rng.integers(0, 256, shape), 0).astype(np.uint8)
    masks["rock"][masks["rock"] > 100] = 0          # never dominant
    return masks, _blocky(rng, shape, 0.7, 31, (5, 6))


def _whole_map_coverage(masks, land):
    """``compute_coverage_stats``'s figures as it took them: every test a
    boolean raster of the whole map."""
    h, w = next(iter(masks.values())).shape
    total_pixels = h * w
    coverage = {}
    for name, mask in masks.items():
        dominant_pixels = int((mask > 128).sum())
        any_pixels = int((mask > 0).sum())
        mean_val = float(mask.mean())
        coverage[name] = {
            "percentage": round(dominant_pixels / total_pixels * 100, 1),
            "any_coverage_pct": round(any_pixels / total_pixels * 100, 1),
            "pixels_dominant": dominant_pixels,
            "pixels_any": any_pixels,
            "mean_value": round(mean_val, 1),
        }
    on_land = {name: int(((mask > 128) & land).sum()) for name, mask in masks.items()}
    return coverage, on_land


@pytest.mark.parametrize("budget", [400, 9000, 12 * 1024 * 1024])
def test_pixels_counted_in_strips_are_the_whole_maps(budget, monkeypatch):
    masks, land = _uint8_masks(3)
    want, on_land = _whole_map_coverage(masks, land)
    # Populated control: the surfaces differ, on land and off it.
    assert len({v["pixels_dominant"] for v in want.values()}) == len(masks)
    assert all(0 < on_land[n] < want[n]["pixels_dominant"] for n in masks if n != "rock")
    assert want["rock"]["pixels_dominant"] == 0 < want["rock"]["pixels_any"]

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    assert (tiles.strip_rows(150, 4) < 100) == (budget < 12 * 1024 * 1024)
    stats = smg.compute_coverage_stats(masks, land=land)
    assert stats["per_surface"] == want
    assert stats["recommended_default"] == max(on_land, key=on_land.get)
    for name, mask in masks.items():
        assert smg._count_pixels(lambda m, on: (m > 128) & on, mask, land) == on_land[name]
        ships = (
            int((mask >= smg.MEANINGFUL_INTENSITY).sum()) >= max(1, mask.size // 1000)
            or int((mask > smg.STRONG_SURFACE_INTENSITY).sum()) >= smg.MIN_STRONG_SURFACE_PIXELS
        )
        assert smg._mask_ships(mask, mask.size) == ships
    faint = np.zeros((100, 150), dtype=np.uint8)
    faint[::7, ::5] = 40
    assert not smg._mask_ships(faint, faint.size) and smg._mask_ships(masks["asphalt"], faint.size)


@pytest.mark.parametrize("workers", [1, 3, 12])
def test_block_maxima_side_by_side_are_the_ones_in_turn(workers):
    from services.utils import parallel

    masks, _ = _uint8_masks(4, shape=(100, 150))     # not whole blocks: padded
    names = list(masks)
    want = np.stack([smg._block_max(masks[n], 32) for n in names])
    assert len({want[i].tobytes() for i in range(len(names))}) == len(names), "populated control"

    token = parallel._share.set(workers)
    try:
        got = smg.check_block_saturation(masks)
    finally:
        parallel._share.reset(token)
    _same_bits(got["block_max"], want, "block maxima")
    assert got["surface_order"] == names
    over = (want > smg.BLOCK_SURFACE_THRESHOLD).sum(axis=0)
    assert got["violations"] == int((over > smg.MAX_SURFACES_PER_BLOCK).sum()) > 0


def test_side_by_side_keeps_the_order_and_raises():
    import time

    def slow_first(i):
        time.sleep(0.05 if i == 0 else 0.0)
        return i * i

    assert smg._side_by_side(slow_first, range(9)) == [i * i for i in range(9)]
    assert smg._side_by_side(slow_first, []) == []

    def fails_on_three(i):
        if i == 3:
            raise OSError("disk full")
        return i

    with pytest.raises(OSError):
        smg._side_by_side(fails_on_three, range(6))


# --- step 3, the sea's rings -------------------------------------------------

def _whole_map_sea_rings(sand, edge, sea_distance, not_rock_cover, sea_sand_px, sea_fade_px):
    """The tails of ``_compute_sand`` and ``_compute_water_edge`` as they
    were (without the mapped beaches, which come after)."""
    if sea_distance is not None:
        sea_sand = np.clip(
            (sea_sand_px + sea_fade_px - sea_distance) / sea_fade_px, 0.0, 1.0,
        )
        sand = np.maximum(sand, sea_sand)
    sand *= not_rock_cover

    if sea_distance is not None:
        centre = sea_sand_px + sea_fade_px
        sea_edge = 0.7 * np.clip(
            1.0 - np.abs(sea_distance - centre) / sea_fade_px, 0.0, 1.0,
        )
        edge = np.maximum(edge, sea_edge)
    return sand, edge * not_rock_cover


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("sea", [True, False])
@pytest.mark.parametrize("rock_dtype", [np.float32, np.float64])
def test_the_sea_rings_in_tiles_are_the_whole_maps(budget, sea, rock_dtype, monkeypatch):
    rng = np.random.default_rng(21)
    shape = (120, 277)
    lake_sand = np.where(_blocky(rng, shape, 0.2, 17), rng.random(shape), 0.0).astype(np.float32)
    lake_edge = np.where(_blocky(rng, shape, 0.2, 23, (5, 5)), rng.random(shape) * 0.7, 0.0).astype(np.float32)
    # The sea along the left side: the distance grows to the right.
    sea_distance = (np.arange(shape[1], dtype=np.float32)[np.newaxis, :] * 0.25
                    + rng.random(shape).astype(np.float32)) if sea else None
    not_rock = (1.0 - np.where(_blocky(rng, shape, 0.3, 29, (7, 1)), rng.random(shape), 0.0)).astype(rock_dtype)
    sea_sand_px, sea_fade_px = 7.5, 12.5
    want_sand, want_edge = _whole_map_sea_rings(
        lake_sand.copy(), lake_edge.copy(), sea_distance, not_rock, sea_sand_px, sea_fade_px,
    )

    # Populated control: full sand by the sea, its fade, none far off; the
    # ring beyond it; a lake's ring stronger than the sea's and weaker; rock.
    lakes_only = lake_sand.copy()
    lakes_only *= not_rock
    if sea:
        near, far = sea_distance < 7.0, sea_distance > 40.0
        assert (want_sand[near & (not_rock == 1)] == 1).all() and near.any()
        assert ((want_sand > lake_sand) & (want_sand < 1) & (not_rock == 1)).any()
        assert (want_sand[far] == lakes_only[far]).all() and (want_sand[far] > 0).any()
        assert (want_edge > lake_edge).any() and ((want_edge == lake_edge) & (lake_edge > 0)).any()
        assert want_edge.max() <= 0.7
    else:
        assert (want_sand == lakes_only).all()
    assert ((not_rock < 1) & (lake_sand > 0)).any()
    assert want_sand.dtype == np.float32 and want_edge.dtype == rock_dtype

    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", budget)
    by_the_sea = {"sea_distance": sea_distance} if sea else {}
    flags = {"has_sea": sea, "sea_sand_px": sea_sand_px, "sea_fade_px": sea_fade_px}
    sand = smg.in_tiles(
        {"ring": lake_sand.copy(), "not_rock_cover": not_rock, **by_the_sea},
        [smg._sand_by_the_sea], flags=flags,
    )[0]["ring"]
    edge = smg.in_tiles(
        {"ring": lake_edge.copy(), "not_rock_cover": not_rock, **by_the_sea},
        [smg._water_edge_by_the_sea], flags=flags,
    )[0]["ring"]
    _same_bits(sand, want_sand, "sand")
    _same_bits(edge, want_edge, "water edge")


def test_the_masks_saved_side_by_side_are_the_ones_saved_in_turn(tmp_path, monkeypatch):
    """Step 7 through ``generate_surface_masks``: the PNGs written on one
    thread, one after another as they were, and on twelve."""
    import threading
    from pathlib import Path

    from PIL import Image

    from tests.test_surface_mask_memory_687 import _run

    saved_on = []
    save = Image.Image.save

    def spy(self, fp, *args, **kwargs):
        saved_on.append((Path(str(fp)).name, threading.current_thread().name))
        return save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", spy)
    runs = {}
    for workers in (1, 12):
        monkeypatch.setattr(smg, "default_workers", lambda workers=workers: workers)
        folder = tmp_path / f"workers_{workers}"
        folder.mkdir()
        saved_on.clear()
        result, hashes, _ = _run(folder, monkeypatch, "0")
        mask_files = [
            (name, on) for name, on in saved_on
            if name.startswith("surface_") and name != "surface_preview.png"
        ]
        masks = [name for name, on in mask_files]
        threads = {on for name, on in mask_files}
        runs[workers] = (hashes, list(result["masks"]), result["coverage"], sorted(masks), threads)

    in_turn, side_by_side = runs[1], runs[12]
    # Populated control: several masks, saved on the caller's thread in one
    # run and on the pool's threads in the other.
    assert len(in_turn[0]) >= 6 and len(in_turn[3]) >= 5
    assert all(not name.startswith("side-by-side") for name in in_turn[4])
    assert all(name.startswith("side-by-side") for name in side_by_side[4]) and len(side_by_side[4]) > 1
    assert side_by_side[0] == in_turn[0], "the same bytes in every file"
    assert side_by_side[1] == in_turn[1], "the masks in the same order"
    assert side_by_side[2] == in_turn[2] and side_by_side[3] == in_turn[3]


def test_every_land_cover_above_the_treeline_keeps_the_rock_off(tmp_path):
    """Step 3 through ``generate_surface_masks``: the treeline's rock gives
    way to each land cover, not to one of them twice. (No polygon paints
    the meadow surface before step 4: a mapped meadow is fell, #543.)"""
    from tests.test_land_cover_surfaces import H, W, _fc, _rect, _run

    elevation = np.full((H + 1, W + 1), 2000.0, dtype=np.float32)
    places = {"heath": (20, 20, 80, 70), "fell": (100, 20, 160, 70), "wetland": (20, 90, 80, 140)}
    _, masks = _run(tmp_path, {
        "land_use": _fc([_rect(*places[name], {"type": name}) for name in ("heath", "fell")]),
        "water": _fc([_rect(*places["wetland"], {"water_type": "wetland"})]),
    }, elevation=elevation)
    assert masks["rock"][120, 280] == 255  # control: the treeline rule still runs
    for name, (c0, r0, c1, r1) in places.items():
        row, col = (r0 + r1) // 2, (c0 + c1) // 2
        assert masks[name][row, col] == 255, name
        assert masks["rock"][row, col] == 0, name
