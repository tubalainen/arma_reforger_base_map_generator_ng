"""#600: river banks. The gravel bed thins out over an irregular fringe, the
tall wild grass stands along the bank, crop fields stay off it, and reeds and
bank plants grow along the water."""

from __future__ import annotations

import numpy as np
import pytest

from config.river_banks import (
    RIVER_BANK_CROP_FREE_M,
    RIVER_BANK_GRASS_WEIGHT,
    RIVER_BANK_SPECIES,
    RIVER_REED_SPECIES,
)
from services.river_banks import river_bank_paint

CELL = 2.0
N = 200
BOUNDS = (500000.0, 6500000.0, 500000.0 + N * CELL, 6500000.0 + N * CELL)


def _channel() -> np.ndarray:
    """A straight channel two cells wide across the raster, rows 99-100."""
    channel = np.zeros((N, N), dtype=bool)
    channel[99:101, :] = True
    return channel


class TestPaint:
    def test_nothing_without_a_channel(self):
        paint = river_bank_paint(np.zeros((N, N), dtype=bool), BOUNDS, CELL)
        assert not paint.bed.any() and not paint.bank.any() and not paint.crop_free.any()

    def test_the_channel_is_all_gravel_and_no_grass(self):
        paint = river_bank_paint(_channel(), BOUNDS, CELL)
        assert (paint.bed[99:101] == 1.0).all()
        assert (paint.bank[99:101] == 0.0).all()

    def test_the_fringe_is_partial_and_irregular(self):
        paint = river_bank_paint(_channel(), BOUNDS, CELL)
        for row in (98, 101):                       # one cell out
            beside = paint.bed[row]
            assert 0.05 < beside.mean() < 0.95
            assert beside.std() > 0.1               # not a ruled line
        assert (paint.bed[96] == 0.0).all() and (paint.bed[103] == 0.0).all()

    def test_the_bank_is_tall_grass_fading_out(self):
        paint = river_bank_paint(_channel(), BOUNDS, CELL)
        near = paint.bank[95]                       # 8 m out
        assert near.mean() > 0.3 and near.max() <= RIVER_BANK_GRASS_WEIGHT + 1e-6
        assert (paint.bank[90] == 0.0).all()        # 18 m out
        # irregular outer edge too
        assert paint.bank[94].std() > 0.02

    def test_grass_and_gravel_never_overfill_a_cell(self):
        paint = river_bank_paint(_channel(), BOUNDS, CELL)
        assert (paint.bed + paint.bank <= 1.0 + 1e-6).all()

    def test_crop_keeps_off_the_bank(self):
        paint = river_bank_paint(_channel(), BOUNDS, CELL)
        reach = int(RIVER_BANK_CROP_FREE_M // CELL)
        assert paint.crop_free[99 - reach:101 + reach].all()
        assert not paint.crop_free[:99 - reach - 1].any()

    def test_the_same_bank_every_run(self):
        a = river_bank_paint(_channel(), BOUNDS, CELL)
        b = river_bank_paint(_channel(), BOUNDS, CELL)
        assert np.array_equal(a.bed, b.bed) and np.array_equal(a.bank, b.bank)


class TestTheBedScalesWithTheWater:
    """#677: the fringe and fade were vanilla's (measured on rivers 5 m and
    more wide) whatever the water's width: a grey band two to four times as
    wide as a 1.5-3 m stream."""

    def test_a_narrow_stream_has_no_fringe_past_its_channel(self):
        from config.river_banks import RIVER_BED_FULL_WIDTH_M

        full = river_bank_paint(_channel(), BOUNDS, CELL)
        assert full.bed[98].mean() > 0.05                       # presence: a fringe before
        scale = np.full((N, N), 2.0 / RIVER_BED_FULL_WIDTH_M, dtype=np.float32)
        narrow = river_bank_paint(_channel(), BOUNDS, CELL, scale=scale)
        assert (narrow.bed[99:101] == 1.0).all()
        assert (narrow.bed[:99] == 0.0).all() and (narrow.bed[101:] == 0.0).all()
        # The bank's grass and the crop-free strip keep their widths.
        assert np.array_equal(narrow.crop_free, full.crop_free)
        assert (narrow.bank[95] > 0).mean() >= (full.bank[95] > 0).mean()

    def test_wide_water_keeps_the_full_fringe(self):
        full = river_bank_paint(_channel(), BOUNDS, CELL)
        same = river_bank_paint(_channel(), BOUNDS, CELL, scale=np.ones((N, N), dtype=np.float32))
        assert np.array_equal(full.bed, same.bed)

    def test_the_scale_is_read_at_the_nearest_channel_cell(self):
        scale = np.ones((N, N), dtype=np.float32)
        scale[:, :100] = 0.25                                   # the west half is narrow
        paint = river_bank_paint(_channel(), BOUNDS, CELL, scale=scale)
        assert paint.bed[98, :90].max() == 0.0
        assert paint.bed[98, 110:].mean() > 0.05

    def test_the_raster_follows_each_features_width(self):
        from config.river_banks import RIVER_BED_FULL_WIDTH_M
        from services.surface_mask_generator import river_bed_scale

        box = (13.0, 55.0, 13.004, 55.0023)

        def rect(c0, c1, width_m):
            lng = lambda c: box[0] + c / 128 * (box[2] - box[0])
            ring = [[lng(c0), 55.001], [lng(c1), 55.001], [lng(c1), 55.0012],
                    [lng(c0), 55.0012], [lng(c0), 55.001]]
            return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {"surface": "river_bed", "width_m": width_m}}

        fc = {"type": "FeatureCollection",
              "features": [rect(10, 50, 2.0), rect(70, 110, 12.0)]}
        scale = river_bed_scale(fc, box, 128, 128)
        assert scale is not None
        row = int(np.argmax(scale[:, 30] < 1.0))
        assert scale[row, 30] == pytest.approx(2.0 / RIVER_BED_FULL_WIDTH_M)
        assert scale[row, 90] == 1.0
        wide_only = {"type": "FeatureCollection", "features": [rect(70, 110, 12.0)]}
        assert river_bed_scale(wide_only, box, 128, 128) is None

    def test_a_narrow_run_inside_a_wide_stretch_scales_on_its_own(self):
        from config.river_banks import RIVER_BED_FULL_WIDTH_M
        from services.surface_mask_generator import river_bed_scale

        # Projected metres: a 256 m raster, 2 m cells, a stretch along z=100
        # whose west half is 2 m of water and east half 10 m.
        bounds = (0.0, 0.0, 256.0, 256.0)
        line = [[20.0, 100.0], [120.0, 100.0], [130.0, 100.0], [230.0, 100.0]]
        f = {"type": "Feature", "geometry": None,
             "properties": {"width_m": 10.0, "line": line, "widths": [2.0, 2.0, 10.0, 10.0]}}
        scale = river_bed_scale({"type": "FeatureCollection", "features": [f]}, bounds, 128, 128)
        assert scale is not None
        row = int((256.0 - 100.0) / 2.0)
        assert scale[row, 30] == pytest.approx(2.0 / RIVER_BED_FULL_WIDTH_M)
        assert scale[row, 100] == 1.0

    def test_a_standard_stream_keeps_the_full_fringe(self):
        """Owner, 2026-12-20: a 6 m stream (#718's standard carve) gets the
        full fringe and fade; only narrower water gets less."""
        from config.river_banks import RIVER_BED_FULL_WIDTH_M
        from services.surface_mask_generator import river_bed_scale

        assert RIVER_BED_FULL_WIDTH_M == 6.0
        bounds = (0.0, 0.0, 256.0, 256.0)

        def stream(width_m, z):
            return {"type": "Feature", "geometry": None, "properties": {
                "width_m": width_m, "line": [[20.0, z], [230.0, z]], "widths": None}}

        six = {"type": "FeatureCollection", "features": [stream(6.0, 100.0)]}
        assert river_bed_scale(six, bounds, 128, 128) is None
        both = {"type": "FeatureCollection",
                "features": [stream(6.0, 100.0), stream(4.5, 180.0)]}
        scale = river_bed_scale(both, bounds, 128, 128)
        assert scale is not None
        assert scale[int((256.0 - 100.0) / 2.0), 60] == 1.0
        assert scale[int((256.0 - 180.0) / 2.0), 60] == pytest.approx(4.5 / 6.0)

    def test_the_bed_polygons_carry_the_waters_width(self):
        from services.river_water import RiverStretch, stretch_polygons_projected

        st = RiverStretch(water_type="stream", name="", width_m=2.4,
                          points=[(0.0, 0.0, 0.0), (20.0, 0.0, 0.0)])
        fc = stretch_polygons_projected([st], (0.0, 0.0))
        props = fc["features"][0]["properties"]
        assert props["width_m"] == 2.4
        assert props["line"] == [[0.0, 0.0], [20.0, 0.0]] and props["widths"] is None


class TestSurfaceMasks:
    """Through the whole surface step, on the #569 test scene."""

    @staticmethod
    def _run(out, stretches, fields=None):
        from PIL import Image

        from services.map_generator import step_generate_surface_masks
        from tests import test_building_yards as yards

        osm, _ = yards._scene(with_buildings=False)
        if fields is not None:
            osm["land_use"] = fields
        result = step_generate_surface_masks(
            elevation_array=np.full((yards.N + 1, yards.N + 1), 50.0, dtype=np.float32),
            osm_data=osm, bbox=yards.BBOX, target_resolution=yards.CELL, output_dir=out,
            primary_country="SE", heightmap_dimensions=(yards.N, yards.N),
            transformer=yards._transformer(), building_features={"buildings": []},
            river_stretches=stretches,
        )
        masks = {}
        for name in ("gravel", "meadow", "crop", "grass"):
            path = result["masks"].get(name)
            masks[name] = (np.asarray(Image.open(path), dtype=np.int32) if path
                           else np.zeros((yards.N, yards.N), dtype=np.int32))
        return masks, yards, result

    def test_tall_grass_along_the_bank(self, tmp_path):
        from services.river_water import RiverStretch

        z = 800.0
        stretch = RiverStretch("stream", "", 3.0, [(300.0, 40.0, z), (700.0, 39.0, z)])
        (tmp_path / "wet").mkdir()
        (tmp_path / "dry").mkdir()
        wet, yards, result = self._run(tmp_path / "wet", [stretch])
        dry, _, _ = self._run(tmp_path / "dry", None)
        row = int(yards.N - z / yards.CELL)
        cols = slice(int(320 / yards.CELL), int(680 / yards.CELL))
        for side in (-1, 1):
            bank = wet["meadow"][row + 4 * side, cols]      # 8 m out
            assert bank.mean() > 60
            assert dry["meadow"][row + 4 * side, cols].mean() < bank.mean() - 50
        assert result["river_bank"]["grass_cells"] > 0

    def test_a_field_stops_short_of_the_water(self, tmp_path):
        from services.river_water import RiverStretch
        from tests import test_building_yards as yards

        z = 800.0
        stretch = RiverStretch("stream", "", 3.0, [(300.0, 40.0, z), (700.0, 39.0, z)])
        # A crop field over the whole stretch, in the scene's own CRS.
        fields = _field_over(yards, 280.0, z - 60.0, 720.0, z + 60.0)
        (tmp_path / "wet").mkdir()
        (tmp_path / "dry").mkdir()
        wet, _, _ = self._run(tmp_path / "wet", [stretch], fields)
        dry, _, _ = self._run(tmp_path / "dry", None, fields)
        row = int(yards.N - z / yards.CELL)
        cols = slice(int(340 / yards.CELL), int(660 / yards.CELL))
        assert dry["crop"][row - 2:row + 3, cols].min() > 200      # control: the field is there
        reach = int(np.ceil(RIVER_BANK_CROP_FREE_M / yards.CELL))
        assert wet["crop"][row - reach:row + 1 + reach, cols].max() == 0
        assert wet["crop"][row + 10, cols].min() > 100            # 20 m out: still a field


def _field_over(yards, x0, y0, x1, y1):
    """Farmland over x0..x1, y0..y1 metres from the scene's corner."""
    ring = [yards._ll(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    return yards._fc(yards._poly(ring, type="farmland"))


class TestSpecies:
    def test_reeds_are_phragmites(self):
        assert RIVER_REED_SPECIES and all("phragmites" in k.path for k in RIVER_REED_SPECIES)
        assert sum(k.weight for k in RIVER_REED_SPECIES) == pytest.approx(100.0)

    def test_the_bank_is_led_by_willow_and_holds_alder(self):
        assert "salix_cinerea" in RIVER_BANK_SPECIES[0].path
        assert any("alnus_glutinosa" in k.path for k in RIVER_BANK_SPECIES)
        assert not any("phragmites" in k.path for k in RIVER_BANK_SPECIES)


# ---------------------------------------------------------------------------
# The plants (services.shrub_line_planting)
# ---------------------------------------------------------------------------

def _planting(crops=(), water=(), land=()):
    """A stub generator with one 3 m stream along z = 0, x 0..400."""
    from services.river_water import RiverStretch
    from services.shrub_line_planting import ShrubLinePlanting

    crop_list = list(crops)
    land_list = list(land)        # (type, polygon): the edge band's closed land use

    class Stub(ShrubLinePlanting):
        _power_corridor_ids = set()
        _building_boxes = []
        _water_layer_ids = set()

        def _edge_closed_land(self, skip=()):
            return [poly for kind, poly in land_list if kind not in skip]

        def _crop_fields_local(self):
            return crop_list

        def _mown_grass_local(self):
            return []

    g = Stub()
    g._water_ground = list(water)
    g.cell_size, g.map_name, g.ditch_mask = 2.0, "banks", None
    g._culvert_xz, g.road_bridges, g.rail_features = [], [], None
    g._shrub_road_edges = lambda: ([], [])
    g._shrub_rail_edges = lambda: []
    g._shrub_pond_edges = lambda: []
    g._terrain_mask = lambda *a: None
    g.river_stretches = [RiverStretch("stream", "", 3.0, [(0.0, 10.0, 0.0), (400.0, 9.0, 0.0)])]
    return g


def _planted(g, clear=()):
    from services.shrub_line_planting import SHRUB_LINE_SPECIES

    planted = g._plant_shrub_lines([], None, None, list(clear), None)
    paths = np.array([SHRUB_LINE_SPECIES[k].path for k in planted.kind]) if len(planted) else np.array([])
    reed = np.array(["phragmites" in p for p in paths], dtype=bool)
    return planted, reed


class TestPlants:
    def test_reeds_at_the_water_and_bushes_along_the_bank(self):
        g = _planting()
        planted, reed = _planted(g)
        assert g.shrub_line_counts["river_reeds"] > 0 and g.shrub_line_counts["river_banks"] > 0
        off = np.abs(planted.z)
        assert reed.sum() > 10 and (~reed).sum() > 20
        assert (off[reed] >= 1.5 - 0.75 - 1e-6).all() and (off[reed] <= 1.5 + 8.0).all()
        assert np.median(off[reed]) < 1.5 + 3.0                 # mostly at the water
        assert (off[~reed] >= 1.5 + 0.5 - 1e-6).all() and (off[~reed] <= 1.5 + 20.0).all()
        # both sides
        assert (planted.z[reed] > 0).any() and (planted.z[reed] < 0).any()

    def test_reeds_stand_in_the_streams_clear_ground_but_bushes_do_not(self):
        from shapely.geometry import LineString

        water = LineString([(0.0, 0.0), (400.0, 0.0)]).buffer(2.5)
        g = _planting(water=[water])
        planted, reed = _planted(g, clear=[water])
        off = np.abs(planted.z)
        assert (off[reed] < 2.5).any()
        assert (off[~reed] >= 2.5).all()

    def test_between_crop_fields_only_the_strip_is_planted(self):
        from shapely.geometry import box

        from config.rivers import RIVER_BED_MARGIN_M

        field = box(-50.0, -100.0, 450.0, 100.0)
        g = _planting(crops=[field])
        planted, reed = _planted(g)
        strip = 1.5 + RIVER_BED_MARGIN_M + RIVER_BANK_CROP_FREE_M
        assert len(planted) > 10                                   # presence
        assert (np.abs(planted.z) <= strip + 1e-6).all()

    def test_a_stream_through_a_village_keeps_its_banks(self):
        """OSM's residential outline covers the meadows a stream runs through
        in a village: open to the reeds and bushes, while a cemetery stays
        closed."""
        from shapely.geometry import box

        village = box(-50.0, -100.0, 200.0, 100.0)
        cemetery = box(200.0, -100.0, 450.0, 100.0)
        planted, reed = _planted(_planting(land=[("residential", village), ("cemetery", cemetery)]))
        assert reed.sum() > 5 and (~reed).sum() > 10                # presence
        assert (planted.x < 200.0 + 1e-6).all()

    def test_off_when_disabled(self, monkeypatch):
        import services.shrub_line_planting as slp

        monkeypatch.setattr(slp, "RIVER_BANKS_ENABLED", False)
        g = _planting()
        planted, reed = _planted(g)
        assert len(planted) == 0
