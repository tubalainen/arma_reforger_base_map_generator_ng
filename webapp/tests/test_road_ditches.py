"""
Ditches beside rural roads on Nordic maps (issue #332).

Every guard here first shows the ditch it guards against: a road that may
have one is shown to get one on the same fixture, so an exclusion cannot pass
because nothing was ever cut.
"""

from __future__ import annotations

import numpy as np
import pytest

from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_DEPTH_M,
    ROAD_DITCH_DEPTH_RANGE_M,
    ROAD_DITCH_GRADE_CUT_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
    ROAD_DITCH_PROP,
    ROAD_DITCH_RELIEF_CAP_M,
    ROAD_DITCH_WOBBLE_M,
    ROAD_SURFACE_PROP,
    ROAD_WIDTH_PROP,
)
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import build_road_bed
from services.road_processor import (
    classify_road_features,
    feature_built_width_m,
    road_may_have_ditch,
)
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}
X = 500.0                                   # the north-south road


@pytest.fixture(autouse=True)
def _unbroken_ditches(request, monkeypatch):
    """The ditch's own shape is tested along an unbroken ditch of one depth.
    The field and forest entrances are switched off here, except in the tests
    about them, and so is the depth's irregularity, except in the tests about
    the depth. (On a plane the land moves the depth nowhere: no relief, and
    the fixture's grade is below ``ROAD_DITCH_GRADE_FULL``.)"""
    import services.road_bed as road_bed
    name = request.node.cls.__name__ if request.node.cls is not None else ""
    if name != "TestTheDepth":
        monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", 0.0)
    # The drawn entrances are off since #627; their machinery is still tested.
    monkeypatch.setattr(
        road_bed, "ROAD_DITCH_CROSSING_EVERY_M",
        (80.0, 250.0) if name == "TestEntrances" else None,
    )


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _terrain(cross=0.04, along=0.02):
    """A plane falling ``cross`` to the east and rising ``along`` to the north."""
    x, z = _grid()
    return 60.0 - cross * x + along * z


def _road(transformer, points, highway="unclassified", ditch=True, width=8.0, **extra):
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points]
    props = {
        "highway": highway, ROAD_SURFACE_PROP: "asphalt", ROAD_WIDTH_PROP: width,
        ROAD_DITCH_PROP: ditch,
    }
    props.update(extra)
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props}


def _main(transformer, **kw):
    return _road(transformer, [(X, z) for z in range(100, 925, 8)], **kw)


def _collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _half(transformer):
    return feature_built_width_m(_main(transformer)) / 2.0 + ROAD_BED_MARGIN_M


def _bottom_offset(transformer):
    """Metres from the centre line to the middle of the ditch bottom."""
    return _half(transformer) + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M / 2.0


def _below_road(terrain, offset, x=X, z_from=200, z_to=800):
    """How far the ground at ``offset`` metres east of the road lies below the
    road's centre line, at every metre along it."""
    zs = np.arange(z_from, z_to, 1.0)
    centre = sample_surface_local(terrain, np.full_like(zs, x), zs, SIZE)
    side = sample_surface_local(terrain, np.full_like(zs, x + offset), zs, SIZE)
    return centre - side


def _bed(terrain, transformer, *roads, **kw):
    out, stats = build_road_bed(terrain, _collection(*roads), transformer, CELL, **kw)
    assert stats is not None
    return out, stats


# ---------------------------------------------------------------------------
# Which roads may have one
# ---------------------------------------------------------------------------

class TestWhichRoads:
    @pytest.mark.parametrize("country", ["SE", "NO", "DK", "FI", "se"])
    def test_rural_roads_of_the_nordic_countries(self, country):
        for highway in ("primary", "tertiary", "unclassified", "residential", "track"):
            assert road_may_have_ditch({"highway": highway}, country)

    @pytest.mark.parametrize("country", ["FR", "DE", "EE", "", None])
    def test_no_other_country(self, country):
        assert not road_may_have_ditch({"highway": "unclassified"}, country)

    @pytest.mark.parametrize(
        "highway", ["service", "footway", "path", "cycleway", "bridleway",
                    "living_street", "primary_link", "motorway_link"],
    )
    def test_not_these_classes(self, highway):
        assert road_may_have_ditch({"highway": "unclassified"}, "SE")
        assert not road_may_have_ditch({"highway": highway}, "SE")

    @pytest.mark.parametrize("key", ["bridge", "tunnel"])
    def test_not_off_the_ground(self, key):
        assert road_may_have_ditch({"highway": "tertiary", key: "no"}, "SE")
        assert not road_may_have_ditch({"highway": "tertiary", key: "yes"}, "SE")

    def test_the_classifier_stamps_it(self, transformer):
        raw = _main(transformer)
        for key in (ROAD_SURFACE_PROP, ROAD_WIDTH_PROP, ROAD_DITCH_PROP):
            del raw["properties"][key]
        swedish = classify_road_features(_collection(raw), None, "SE")
        french = classify_road_features(_collection(raw), None, "FR")
        assert swedish["features"][0]["properties"][ROAD_DITCH_PROP] is True
        assert french["features"][0]["properties"][ROAD_DITCH_PROP] is False


# ---------------------------------------------------------------------------
# The ditch
# ---------------------------------------------------------------------------

class TestTheDitch:
    def test_a_ditch_on_both_sides(self, transformer):
        terrain = _terrain()
        out, stats = _bed(terrain, transformer, _main(transformer))
        bottom = _bottom_offset(transformer)
        for side in (bottom, -bottom):
            below = _below_road(out, side)
            # Measured from the road, the downhill side also falls with the
            # plane; the bottom is cut below the lower of the two.
            natural = _below_road(terrain, side)
            assert (below >= np.maximum(natural, 0.0) + 0.4).mean() > 0.95, side
        assert stats["ditch_roads"] == 1 and stats["ditch_cells"] > 500
        ditch = stats["ditch"]
        assert ditch.dtype == bool and ditch.any() and not (ditch & stats["flat"]).any()

    def test_the_road_keeps_its_level_bed(self, transformer):
        terrain = _terrain()
        with_ditch, _ = _bed(terrain, transformer, _main(transformer))
        without, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        _, flat_stats = _bed(terrain, transformer, _main(transformer, ditch=False))
        flat = flat_stats["flat"]
        assert flat.sum() > 1000
        assert np.array_equal(with_ditch[flat], without[flat])
        # And the edge of the built road stands on that bed.
        edge = feature_built_width_m(_main(transformer)) / 2.0
        for side in (edge, -edge):
            assert np.abs(_below_road(with_ditch, side) - _below_road(without, side)).max() < 0.01

    def test_its_inner_side_is_the_designed_slope(self, transformer):
        """From the edge of the level bed the ground falls in a straight line
        to the bottom, ROAD_DITCH_DEPTH_M below the lower of the road and the natural
        ground. The road's own shoulder, laid after the ditch, must not pull
        it back up (on both sides: one is uphill, one downhill)."""
        terrain = _terrain()
        out, _ = _bed(terrain, transformer, _main(transformer))
        half = _half(transformer)
        for sign in (1, -1):
            for into in (1.0, 2.0):
                side = sign * (half + into)
                natural = _below_road(terrain, side)
                design = (np.maximum(natural, 0.0) + ROAD_DITCH_DEPTH_M) * (into / ROAD_DITCH_INNER_M)
                assert np.abs(_below_road(out, side) - design).max() < 0.03, side

    def test_it_comes_back_to_natural_ground(self, transformer):
        terrain = _terrain()
        out, _ = _bed(terrain, transformer, _main(transformer))
        beyond = _half(transformer) + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M + 2.0
        assert np.abs(_below_road(out, beyond) - _below_road(terrain, beyond)).max() < 1e-4

    def test_a_road_without_the_stamp_gets_none(self, transformer):
        terrain = _terrain()
        unstamped = _main(transformer)
        del unstamped["properties"][ROAD_DITCH_PROP]
        plain, stats = _bed(terrain, transformer, unstamped)
        refused, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        cut, _ = _bed(terrain, transformer, _main(transformer))
        assert not np.array_equal(plain, cut)             # presence
        assert np.array_equal(plain, refused)
        assert stats["ditch_roads"] == 0 and stats["ditch"] is None

    def test_it_stops_where_the_road_ends(self, transformer):
        """Past a dead end the ditch does not wrap round the road."""
        terrain = _terrain()
        out, _ = _bed(terrain, transformer, _main(transformer))
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        x, z = _grid()
        end = 924.0                       # the road's last vertex
        assert (_below_road(out, _bottom_offset(transformer), z_from=800, z_to=900) > 0.4).all()
        past = (z >= end + ROAD_DITCH_INNER_M) & (np.abs(x - X) < 20.0)
        assert past.sum() > 50
        assert np.array_equal(out[past], plain[past])

    def test_too_steep_a_slope_keeps_the_shoulder(self, transformer):
        bottom = _bottom_offset(transformer)
        gentle, steep = _terrain(cross=0.04), _terrain(cross=0.35)
        out, _ = _bed(gentle, transformer, _main(transformer))
        assert (_below_road(out, -bottom) > 0.4).mean() > 0.95      # presence
        out, stats = _bed(steep, transformer, _main(transformer))
        plain, _ = _bed(steep, transformer, _main(transformer, ditch=False))
        assert np.array_equal(out, plain)
        assert stats["ditch_cells"] == 0


# ---------------------------------------------------------------------------
# Where it is not cut
# ---------------------------------------------------------------------------

class TestWhereNot:
    def test_a_crossing_road_fills_it(self, transformer):
        """A driveway leaves the main road eastwards across its ditch: its
        centre line must not dip into the ditch."""
        terrain = _terrain()
        junction = (X, 500.0)
        main = _road(transformer, [(X, z) for z in range(100, 925, 8)])
        main["geometry"]["coordinates"][50] = list(transformer.local_to_wgs84(*junction))
        drive = _road(
            transformer, [junction] + [(X + dx, 500.0) for dx in range(8, 80, 8)],
            highway="service", ditch=False, width=3.0,
        )
        with_ditch, stats = _bed(terrain, transformer, main, drive)
        without, _ = _bed(terrain, transformer, _road(transformer, [(X, z) for z in range(100, 925, 8)], ditch=False), drive)
        assert stats["ditch_cells"] > 500                              # presence
        # The driveway's bed is no ditch, though it was cut before it was laid.
        assert not (stats["ditch"] & stats["flat"]).any()
        # Along the driveway, across the main road's ditch zone, the ground
        # never drops into the ditch: it is the driveway's own bed. The
        # driveway leaves the main road's level bed (6 m) at the main road's
        # height, 0.24 m over its own ground on this 4 % fall, and is eased
        # back to the natural ground it was given over the 15 m beyond
        # (#662): above it on the way, never under it, and on it from there.
        xs = np.arange(X + 6.0, X + 30.0, 0.5)
        zs = np.full_like(xs, 500.0)
        along = sample_surface_local(with_ditch, xs, zs, SIZE)
        natural = sample_surface_local(terrain, xs, zs, SIZE)
        assert (along - natural).min() > -0.05
        assert (along - natural).max() < 0.04 * 6.0 + 0.05
        past_the_ease = xs >= X + 6.0 + 15.0 + 1.0
        assert past_the_ease.sum() >= 10
        assert np.abs(along - natural)[past_the_ease].max() < 0.05
        # Without the driveway the same line runs through the ditch.
        alone, _ = _bed(terrain, transformer, main)
        through = sample_surface_local(alone, xs, zs, SIZE)
        assert (natural - through).max() > 0.5
        # Beside the driveway, further along the main road, the ditch is there.
        assert (_below_road(with_ditch, _bottom_offset(transformer), z_from=560, z_to=800) > 0.4).all()

    def test_no_ditch_where_the_mask_says_so(self, transformer):
        terrain = _terrain()
        x, z = _grid()
        town = (z > 600.0)
        out, stats = _bed(terrain, transformer, _main(transformer), no_ditch_mask=town)
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        bottom = _bottom_offset(transformer)
        assert (_below_road(out, bottom, z_from=200, z_to=560) > 0.4).all()   # presence
        assert np.array_equal(out[town], plain[town])
        # It gets shallower towards the town, not a wall.
        depth = _below_road(out, bottom, z_from=560, z_to=601) - _below_road(plain, bottom, z_from=560, z_to=601)
        assert np.all(np.diff(depth) <= 0.01) and depth[0] > 0.5 and depth[-1] <= 0.3 * depth[0]
        assert stats["ditch_cells"] > 0

    def test_no_ditch_by_the_water(self, transformer):
        terrain = _terrain()
        x, z = _grid()
        pond = (np.abs(x - 520.0) < 6.0) & (np.abs(z - 700.0) < 30.0)
        out, _ = _bed(terrain, transformer, _main(transformer), protect_mask=pond)
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False), protect_mask=pond)
        bottom = _bottom_offset(transformer)
        assert (_below_road(out, bottom, z_from=200, z_to=500) > 0.4).all()   # presence
        assert np.array_equal(out[pond], terrain[pond])
        # The pond and its 6 m bank, grown as the bed grows it.
        from scipy import ndimage
        near = ndimage.binary_dilation(pond, iterations=3)
        assert (near & ~pond).sum() > 50
        # Beyond the bank the ditch comes back over two cells, not at once.
        ring = ndimage.binary_dilation(near, iterations=2) & ~near
        clear = (np.abs(z - 400.0) < 100.0) & (np.abs(x - 520.0) < 20.0)
        full = float((plain - out)[clear].max())
        assert full > 0.5                                                      # presence
        assert ring.sum() > 50 and float((plain - out)[ring].max()) < 0.75 * full
        assert np.array_equal(out[near], plain[near])

    def test_no_ditch_on_a_buildings_apron(self, transformer):
        terrain = _terrain()
        x, z = _grid()
        apron = (x > 505.0) & (x < 530.0) & (np.abs(z - 400.0) < 15.0)
        under = apron & (x > 512.0) & (np.abs(z - 400.0) < 8.0)
        out, _ = _bed(terrain, transformer, _main(transformer), building_masks=(under, apron))
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False), building_masks=(under, apron))
        assert (_below_road(out, -_bottom_offset(transformer)) > 0.4).mean() > 0.95  # presence
        assert apron.sum() > 50
        assert np.array_equal(out[under], terrain[under])
        # A street keeps its level bed on the apron, and nothing more.
        assert np.array_equal(out[apron], plain[apron])


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------

class _Job:
    def __init__(self):
        self.degradations: list = []
        self.logs: list = []

    def add_log(self, message, level="info"):
        self.logs.append((level, message))


class TestTheStep:
    def test_the_step_returns_the_ditch(self, transformer):
        from services import heightmap_generator as hg

        out, stats, flat, _, ditch, _ = hg._road_bed_step(
            _terrain(), _collection(_main(transformer)), transformer, CELL, None, _Job(),
        )
        assert ditch is not None and ditch.any() and not (ditch & flat).any()
        assert "ditch" not in stats and stats["ditch_cells"] == int(ditch.sum())
        import json
        json.dumps(stats)

    def test_buildings_keep_ditches_away(self, transformer):
        from services import heightmap_generator as hg

        mask = hg._no_ditch_mask(None, None, transformer, (N, N), CELL)
        assert mask is None
        x, z = _grid()
        land = (z > 600.0)
        mask = hg._no_ditch_mask(land, None, transformer, (N, N), CELL)
        assert np.array_equal(mask, land)

    def test_no_ditch_beside_a_house(self, transformer):
        """The step keeps ditches 10 m from every building, not only from the
        ones the bed would harm."""
        from config.roads import ROAD_DITCH_BUILDING_CLEAR_M
        from services import heightmap_generator as hg
        from services.building_pads import building_ground_masks

        deep = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et"
        lon, lat = transformer.local_to_wgs84(530.0, 400.0)
        house = {"center": [lon, lat], "enfusion_prefab": deep, "rotation_deg": 0.0,
                 "building_type": "house", "name": "", "osm_id": 1}
        _, apron = building_ground_masks([house], transformer, (N, N), CELL)
        mask = hg._no_ditch_mask(None, [house], transformer, (N, N), CELL)
        assert mask is not None and apron.any() and not (apron & ~mask).any()
        grown = mask & ~apron
        assert grown.sum() > apron.sum()
        x, z = _grid()
        ys, xs = np.nonzero(apron)
        reach = np.hypot(
            x[mask][:, None] - x[ys, xs][None, :], z[mask][:, None] - z[ys, xs][None, :],
        ).min(axis=1).max()
        assert ROAD_DITCH_BUILDING_CLEAR_M - CELL <= reach <= ROAD_DITCH_BUILDING_CLEAR_M + CELL

        terrain = _terrain()
        out, *_, ditch, _ = hg._road_bed_step(
            terrain, _collection(_main(transformer)), transformer, CELL, None, _Job(),
            buildings=[house],
        )
        assert ditch is not None and ditch.any()                        # presence
        assert not (ditch & mask).any()

    def test_urban_land_and_bare_rock_keep_ditches_out(self, transformer):
        """A real land-use polygon through the step's own rasteriser, on the
        terrain's own bounds: it lands where it is drawn."""
        from services import heightmap_generator as hg

        def _area(kind, x0, z0, x1, z1):
            ring = [list(transformer.local_to_wgs84(x, z))
                    for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0))]
            return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {"type": kind}}

        land = _collection(
            _area("residential", 600.0, 300.0, 700.0, 400.0),
            _area("bare_rock", 200.0, 700.0, 260.0, 760.0),
            _area("farmland", 300.0, 100.0, 400.0, 200.0),
        )
        roads = _collection(_main(transformer))
        metadata = {"warped_to_terrain": True, "bounds": transformer.terrain_bounds_projected}
        mask = hg._no_ditch_land_mask(roads, land, transformer, metadata, (N, N))
        assert mask is not None and mask.dtype == bool
        x, z = _grid()
        inside = lambda x0, z0, x1, z1: (x > x0) & (x < x1) & (z > z0) & (z < z1)
        assert mask[inside(604, 304, 696, 396)].all()
        assert mask[inside(204, 704, 256, 756)].all()
        assert not mask[inside(300, 100, 400, 200)].any()
        assert mask.sum() < (inside(596, 296, 704, 404) | inside(196, 696, 264, 764)).sum()
        # Without a road that may have a ditch, nothing is rasterised at all.
        assert hg._no_ditch_land_mask(
            _collection(_main(transformer, ditch=False)), land, transformer, metadata, (N, N),
        ) is None

    def test_a_failed_ditch_costs_only_the_ditch(self, transformer, monkeypatch):
        import services.road_bed as road_bed
        from services import heightmap_generator as hg

        def _boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(road_bed, "_cut_ditches", _boom)
        job = _Job()
        terrain = _terrain()
        out, stats, flat, _, ditch, _ = hg._road_bed_step(
            terrain, _collection(_main(transformer)), transformer, CELL, None, job,
        )
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        assert stats is not None and ditch is None
        assert np.array_equal(out, plain)
        assert [d["key"] for d in job.degradations] == ["road_ditches_unavailable"]

    def test_no_ditch_no_extra_work(self, transformer, monkeypatch):
        """A map outside the Nordic countries never reaches the ditch code."""
        import services.road_bed as road_bed
        from services import heightmap_generator as hg

        def _boom(*args, **kwargs):
            raise AssertionError("no road may have a ditch")

        monkeypatch.setattr(road_bed, "_cut_ditches", _boom)
        monkeypatch.setattr(hg, "_no_ditch_mask", _boom)
        job = _Job()
        out, stats, *_ = hg._road_bed_step(
            _terrain(), _collection(_main(transformer, ditch=False)), transformer, CELL, None, job,
        )
        assert stats is not None and not job.degradations


# ---------------------------------------------------------------------------
# Field and forest entrances
# ---------------------------------------------------------------------------

def _depth_along(out, plain, offset, z_from=110, z_to=915):
    zs = np.arange(z_from, z_to, 1.0)
    xs = np.full_like(zs, X + offset)
    return zs, sample_surface_local(plain, xs, zs, SIZE) - sample_surface_local(out, xs, zs, SIZE)


def _gaps(zs, depth):
    """The stretches, in metres along the road, where the ditch is filled."""
    open_ = depth < 0.05
    runs, start = [], None
    for z, o in zip(zs, open_):
        if o and start is None:
            start = z
        if not o and start is not None:
            runs.append((start, z)); start = None
    if start is not None:
        runs.append((start, zs[-1]))
    return runs


class TestEntrances:
    def test_each_side_is_crossed_now_and_then(self, transformer):
        from config.roads import ROAD_DITCH_CROSSING_WIDTH_M
        from services.road_bed import ROAD_DITCH_CROSSING_EVERY_M   # switched on here

        terrain = _terrain()
        out, _ = _bed(terrain, transformer, _main(transformer))
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        bottom = _bottom_offset(transformer)
        sides = []
        for offset in (bottom, -bottom):
            zs, depth = _depth_along(out, plain, offset)
            assert (depth > 0.4).mean() > 0.7                         # presence
            gaps = _gaps(zs, depth)
            low, high = ROAD_DITCH_CROSSING_EVERY_M
            length = zs[-1] - zs[0]
            assert int(length // high) <= len(gaps) <= int(length // low) + 2
            for a, b in gaps:
                assert b - a >= ROAD_DITCH_CROSSING_WIDTH_M - CELL
            sides.append([round((a + b) / 2) for a, b in gaps])
        # The two sides are crossed at different places: an entrance on one
        # side has none opposite it, within 10 m, on the other.
        right, left = (np.array(c, dtype=float) for c in sides)
        alone = [c for c in right if np.abs(left - c).min() > 10.0]
        assert len(alone) >= 1

    def test_an_entrance_is_level_with_the_road_shoulder(self, transformer):
        terrain = _terrain()
        out, _ = _bed(terrain, transformer, _main(transformer))
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        bottom = _bottom_offset(transformer)
        zs, depth = _depth_along(out, plain, bottom)
        a, b = _gaps(zs, depth)[0]
        mid = (a + b) / 2.0
        xs = np.arange(X + _half(transformer), X + bottom + 6.0, 0.5)
        across = sample_surface_local(out, xs, np.full_like(xs, mid), SIZE)
        assert np.abs(across - sample_surface_local(plain, xs, np.full_like(xs, mid), SIZE)).max() < 0.05

    def test_no_tree_on_an_entrance(self, transformer):
        terrain = _terrain()
        out, stats = _bed(terrain, transformer, _main(transformer))
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        bottom = _bottom_offset(transformer)
        zs, depth = _depth_along(out, plain, bottom)
        a, b = _gaps(zs, depth)[0]
        x, z = _grid()
        on_it = (np.abs(x - (X + bottom)) <= 1.0) & (z >= a + 1) & (z <= b - 1)
        assert on_it.any() and stats["ditch"][on_it].all()
        assert stats["ditch_cells"] < int(stats["ditch"].sum())

    def test_the_same_road_gets_the_same_entrances(self, transformer):
        terrain = _terrain()
        first, _ = _bed(terrain, transformer, _main(transformer))
        again, _ = _bed(terrain, transformer, _main(transformer))
        assert np.array_equal(first, again)
        moved = _road(transformer, [(X, z) for z in range(104, 925, 8)])
        other, _ = _bed(terrain, transformer, moved)
        plain, _ = _bed(terrain, transformer, _main(transformer, ditch=False))
        bottom = _bottom_offset(transformer)
        assert _gaps(*_depth_along(first, plain, bottom)) != _gaps(*_depth_along(other, plain, bottom))


# ---------------------------------------------------------------------------
# The depth follows the land (#337)
# ---------------------------------------------------------------------------

def _valley(rise=0.1, flat=15.0):
    """The road at ``X`` along the floor of a valley ``2 * flat`` m wide whose
    sides rise ``rise`` per metre (a ridge for a negative ``rise``)."""
    x, z = _grid()
    return 60.0 + rise * np.maximum(np.abs(x - X) - flat, 0.0)


def _depth(out, terrain, transformer, z_from=200, z_to=800):
    """The ditch's depth below the lower of the road and the natural ground,
    at the middle of its bottom, every metre along the road, on both sides."""
    offset = _bottom_offset(transformer)
    return np.concatenate([
        _below_road(out, side, z_from=z_from, z_to=z_to)
        - np.maximum(_below_road(terrain, side, z_from=z_from, z_to=z_to), 0.0)
        for side in (offset, -offset)
    ])


class TestTheDepth:
    @pytest.fixture(autouse=True)
    def _steady(self, monkeypatch):
        import services.road_bed as road_bed
        monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", 0.0)

    def test_on_level_open_ground_it_is_the_typical_depth(self, transformer):
        terrain = _terrain(cross=0.0, along=0.0)
        out, _ = _bed(terrain, transformer, _main(transformer))
        depth = _depth(out, terrain, transformer)
        assert np.abs(depth - ROAD_DITCH_DEPTH_M).max() < 0.03

    def test_a_narrow_road_has_its_ditch_beside_what_is_built(self, transformer):
        """#323: a 5 m road is built 5 m wide, and its ditch follows it in,
        as deep as beside an 8 m road. Measured at the deepest point across
        the bottom, which falls between the 2 m cells here."""
        terrain = _terrain(cross=0.0, along=0.0)
        road = _main(transformer, width=5.0)
        assert feature_built_width_m(road) == 5.0
        out, _ = _bed(terrain, transformer, road)
        inner = 5.0 / 2.0 + ROAD_BED_MARGIN_M + ROAD_DITCH_INNER_M
        for sign in (1.0, -1.0):
            deepest = np.max([
                _below_road(out, sign * off)
                for off in np.arange(inner, inner + ROAD_DITCH_BOTTOM_M + 0.01, 0.25)
            ], axis=0)
            assert deepest.size > 500
            assert np.abs(deepest - ROAD_DITCH_DEPTH_M).max() < 0.03, sign
        # The road and its margin stay level.
        for off in (2.5, 4.0 - 0.5):
            assert np.abs(_below_road(out, off)).max() < 0.03, off

    def test_deeper_in_a_hollow_shallower_on_a_crest(self, transformer):
        # Sides steep enough that the relief on both rings passes the cap.
        valley, ridge = _valley(0.3), _valley(-0.3)
        in_valley = _depth(_bed(valley, transformer, _main(transformer))[0], valley, transformer)
        on_ridge = _depth(_bed(ridge, transformer, _main(transformer))[0], ridge, transformer)
        assert np.abs(in_valley - (ROAD_DITCH_DEPTH_M + ROAD_DITCH_RELIEF_CAP_M)).max() < 0.05
        assert np.abs(on_ridge - (ROAD_DITCH_DEPTH_M - ROAD_DITCH_RELIEF_CAP_M)).max() < 0.05

    def test_shallower_where_the_road_is_steep(self, transformer):
        gentle, steep = _terrain(cross=0.0, along=0.01), _terrain(cross=0.0, along=0.10)
        on_gentle = _depth(_bed(gentle, transformer, _main(transformer))[0], gentle, transformer)
        on_steep = _depth(_bed(steep, transformer, _main(transformer))[0], steep, transformer)
        assert np.abs(on_gentle - ROAD_DITCH_DEPTH_M).max() < 0.03
        assert np.abs(on_steep - (ROAD_DITCH_DEPTH_M - ROAD_DITCH_GRADE_CUT_M)).max() < 0.05

    def test_never_outside_its_range(self, transformer, monkeypatch):
        import services.road_bed as road_bed
        monkeypatch.setattr(road_bed, "ROAD_DITCH_RELIEF_CAP_M", 5.0)
        monkeypatch.setattr(road_bed, "ROAD_DITCH_RELIEF_GAIN", 5.0)
        lo, hi = ROAD_DITCH_DEPTH_RANGE_M
        for terrain, bound in ((_valley(0.3), hi), (_valley(-0.3), lo)):
            depth = _depth(_bed(terrain, transformer, _main(transformer))[0], terrain, transformer)
            assert np.abs(depth - bound).max() < 0.05, bound


class TestTheDepthIsUneven:
    """With the irregularity on (``_unbroken_ditches`` leaves it on only for
    ``TestTheDepth``, so it is switched back on here)."""

    @pytest.fixture(autouse=True)
    def _uneven(self, monkeypatch):
        import services.road_bed as road_bed
        monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", ROAD_DITCH_WOBBLE_M)

    def test_it_varies_gently_along_the_road(self, transformer):
        terrain = _terrain(cross=0.0, along=0.0)
        out, _ = _bed(terrain, transformer, _main(transformer))
        depth = _depth(out, terrain, transformer)
        east = depth[: len(depth) // 2]
        assert east.std() > 0.03                                   # it does vary
        assert np.abs(depth - ROAD_DITCH_DEPTH_M).max() <= ROAD_DITCH_WOBBLE_M + 0.03
        assert np.abs(np.diff(east)).max() < 0.03                  # and never steps (per metre)

    def test_the_same_road_gets_the_same_ditch(self, transformer):
        terrain = _terrain(cross=0.0, along=0.0)
        first, _ = _bed(terrain, transformer, _main(transformer))
        second, _ = _bed(terrain, transformer, _main(transformer))
        assert np.array_equal(first, second)


class TestNoDitchOnTheMountain:
    """#391: Kalfjäll is translated to ``fell`` (it was ``bare_rock``), so the
    mountain list must name fell, or a road over the fell gets a ditch."""

    def test_a_road_across_fell_gets_no_ditch_there(self, transformer):
        from services import heightmap_generator as hg

        ring = [list(transformer.local_to_wgs84(x, z))
                for x, z in ((X - 80, 400.0), (X + 80, 400.0), (X + 80, 600.0),
                             (X - 80, 600.0), (X - 80, 400.0))]
        fell = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"type": "fell"}}
        roads = _collection(_main(transformer))
        metadata = {"warped_to_terrain": True, "bounds": transformer.terrain_bounds_projected}
        no_ditch = hg._no_ditch_land_mask(roads, _collection(fell), transformer, metadata, (N, N))
        assert no_ditch is not None and no_ditch.any()
        *_, ditch, _ = hg._road_bed_step(
            _terrain(), roads, transformer, CELL, None, _Job(), no_ditch_land=no_ditch,
        )
        x, z = _grid()
        assert ditch is not None and ditch[z < 350].any()               # presence
        assert not ditch[(z > 410) & (z < 590)].any()
