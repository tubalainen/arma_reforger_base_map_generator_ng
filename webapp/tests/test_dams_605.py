"""
Dams (#605): fetched from OSM and raised as earth embankments.

The owner's SE_59N_15E map has a dam (OSM way 218440492, ``waterway=dam``,
a 48 m line across a river) that the generator never fetched: the water
carve ran straight through it. Each fixture below first shows the thing a
test guards is there (the carved channel under the line, the water polygon
under the dam), so no guard passes over an empty fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.dams import (  # noqa: E402
    DAM_CREST_WIDTH_M,
    DAM_FREEBOARD_M,
    DAM_MAX_HEIGHT_M,
    DAM_SIDE_SLOPE_RUN,
)
from services import osm_service  # noqa: E402
from services import surface_mask_generator as smg  # noqa: E402
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.dams import crest_width_m, dam_crests, raise_dams  # noqa: E402
from services.heightmap_generator import _raise_dams_step  # noqa: E402

CELL = 2.0
N = 257                        # vertices per side: a 512 m terrain
SIZE = (512.0, 512.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.01, "north": 59.005}
WATER = 3.0                    # the upstream water level


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _px(x, z):
    """Column, row of the vertex at local (x, z)."""
    return int(round(x / CELL)), int(round((N - 1) - z / CELL))


def _dam(transformer, points_xz, **props) -> dict:
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points_xz]
    closed = len(points_xz) > 3 and points_xz[0] == points_xz[-1]
    geom = ({"type": "Polygon", "coordinates": [coords]} if closed
            else {"type": "LineString", "coordinates": coords})
    return {"type": "Feature", "geometry": geom,
            "properties": {"osm_id": 218440492, "kind": "area" if closed else "line", **props}}


def _fc(*features) -> dict:
    return {"type": "FeatureCollection", "features": list(features)}


def _valley():
    """A river valley running north-south down the middle: banks at 8 m,
    falling to a channel carved to 1 m, 60 m wide, at x = 226..286."""
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    x = cols * CELL
    ground = np.clip(1.0 + np.abs(x - 256.0) * 0.25 - 7.5, 1.0, 8.0)
    return ground


# Across the valley at z = 256, from bank to bank.
LINE = [(180.0, 256.0), (332.0, 256.0)]


def _levels():
    """Standing water upstream (north of the dam) at WATER."""
    levels = np.full((N, N), np.nan)
    _, row = _px(0, 256.0)
    channel = _valley() < 2.0
    levels[:row - 3][channel[:row - 3]] = WATER
    return levels


class TestFetch:
    def test_dams_are_asked_for_as_ways(self):
        query = osm_service.build_overpass_query(BBOX, ["dams"])
        assert 'way["waterway"="dam"]' in query

    def test_only_dam_ways_match(self):
        assert osm_service._matches_category("dams", "way", {"waterway": "dam"})
        assert not osm_service._matches_category("dams", "node", {"waterway": "dam"})
        assert not osm_service._matches_category("dams", "way", {"waterway": "weir"})
        # A dam is never water: it must not be carved as a stream.
        assert not osm_service._matches_category("water", "way", {"waterway": "dam"})

    def test_line_and_area(self):
        geometry = [{"lat": 59.0, "lon": 16.0}, {"lat": 59.0, "lon": 16.001},
                    {"lat": 59.001, "lon": 16.001}]
        line = {"type": "way", "id": 1, "tags": {"waterway": "dam", "width": "6"},
                "geometry": geometry}
        area = {"type": "way", "id": 2, "tags": {"waterway": "dam"},
                "geometry": geometry + [geometry[0]]}
        node = {"type": "node", "id": 3, "lat": 59.0, "lon": 16.0, "tags": {"waterway": "dam"}}
        features = osm_service._process_dam_elements([line, area, node])
        assert [f["geometry"]["type"] for f in features] == ["LineString", "Polygon"]
        assert [f["properties"]["kind"] for f in features] == ["line", "area"]
        assert features[0]["properties"]["width"] == "6"

    def test_split_puts_a_dam_in_dams_only(self):
        elem = {"type": "way", "id": 1, "tags": {"waterway": "dam"}, "geometry": []}
        buckets = osm_service.split_elements_by_category([elem], ["water", "dams"])
        assert buckets["dams"] == [elem]
        assert buckets["water"] == []


class TestCrestWidth:
    @pytest.mark.parametrize("tag,width", [
        ("", DAM_CREST_WIDTH_M), ("8", 8.0), ("6 m", 6.0), ("7,5", 7.5),
        ("1", 3.0), ("500", 30.0), ("wide", DAM_CREST_WIDTH_M), ("-4", DAM_CREST_WIDTH_M),
    ])
    def test_width_tag(self, tag, width):
        assert crest_width_m({"width": tag}) == width


class TestEmbankment:
    def test_the_carve_runs_through_the_dam_without_it(self, transformer):
        ground = _valley()
        crest = dam_crests(_fc(_dam(transformer, LINE)), transformer, ground.shape, CELL)
        assert len(crest) == 1
        assert ground[crest[0]["crest"]].min() == pytest.approx(1.0)

    def test_crest_clears_the_water_and_meets_the_banks(self, transformer):
        ground = _valley()
        raised, result = raise_dams(
            ground, _fc(_dam(transformer, LINE)), transformer, CELL, levels=_levels(),
        )
        assert result is not None
        crest = result["crest"]
        stats = result["stats"]["crests"][0]
        # Both ends stand on the 8 m bank: the crest is level with it.
        assert stats["abutment_m"] == pytest.approx(8.0)
        assert stats["water_m"] == pytest.approx(WATER)
        top = raised[crest]
        assert top.min() == pytest.approx(8.0)
        assert top.max() == pytest.approx(8.0)
        # At least two cells wide across the channel.
        col, _ = _px(256.0, 256.0)
        assert crest[:, col].sum() >= 2

    def test_only_raises(self, transformer):
        ground = _valley()
        raised, _ = raise_dams(ground, _fc(_dam(transformer, LINE)), transformer, CELL,
                               levels=_levels())
        assert (raised >= ground - 1e-9).all()
        assert (raised > ground + 0.05).any()

    def test_side_slopes(self, transformer):
        ground = _valley()
        raised, result = raise_dams(ground, _fc(_dam(transformer, LINE)), transformer, CELL,
                                    levels=_levels())
        col, row = _px(256.0, 256.0)
        profile = raised[:, col]
        # North of the crest the embankment falls at 1 : DAM_SIDE_SLOPE_RUN.
        top = np.nonzero(result["crest"][:, col])[0].min()
        assert profile[top - 1] == pytest.approx(8.0 - CELL / DAM_SIDE_SLOPE_RUN)
        steps = np.abs(np.diff(profile))
        assert steps.max() <= CELL / DAM_SIDE_SLOPE_RUN + 1e-9
        # And meets the channel bed further out.
        assert profile[top - 20] == pytest.approx(1.0)

    def test_dam_in_open_water_clears_it_by_the_freeboard(self, transformer):
        """A dam drawn wholly in the water, its ends on the bed: the water
        level sets the crest, not the bed under its ends."""
        ground = _valley()
        line = [(240.0, 256.0), (272.0, 256.0)]
        raised, result = raise_dams(ground, _fc(_dam(transformer, line)), transformer, CELL,
                                    levels=_levels())
        assert result["stats"]["crests"][0]["abutment_m"] == pytest.approx(1.0)
        assert raised[result["crest"]].min() == pytest.approx(WATER + DAM_FREEBOARD_M)

    def test_river_profiles_set_the_level_too(self, transformer):
        ground = _valley()
        col, row = _px(256.0, 256.0)
        rows = np.arange(row - 40, row + 40, dtype=np.float64)
        profile = {"px": np.column_stack([np.full_like(rows, col), rows]),
                   "level": np.linspace(10.0, 2.0, len(rows))}
        line = [(240.0, 256.0), (272.0, 256.0)]
        _, result = raise_dams(ground, _fc(_dam(transformer, line)), transformer, CELL,
                               river_profiles=[profile])
        # The highest sample within reach of the crest, upstream.
        water = result["stats"]["crests"][0]["water_m"]
        assert 2.0 < water < 10.0
        assert result["stats"]["crests"][0]["crest_m"] == pytest.approx(water + DAM_FREEBOARD_M)

    def test_height_is_capped(self, transformer):
        ground = _valley()
        levels = np.full_like(ground, np.nan)
        levels[_valley() < 2.0] = 100.0
        line = [(240.0, 256.0), (272.0, 256.0)]
        raised, result = raise_dams(ground, _fc(_dam(transformer, line)), transformer, CELL,
                                    levels=levels)
        assert raised.max() == pytest.approx(1.0 + DAM_MAX_HEIGHT_M)

    def test_area_dam(self, transformer):
        ground = _valley()
        ring = [(210.0, 250.0), (302.0, 250.0), (302.0, 262.0), (210.0, 262.0), (210.0, 250.0)]
        raised, result = raise_dams(ground, _fc(_dam(transformer, ring)), transformer, CELL,
                                    levels=_levels())
        crest = result["crest"]
        col, row = _px(256.0, 256.0)
        assert crest[row, col]
        assert crest[:, col].sum() >= 6
        # The long axis runs across the valley, bank to bank.
        assert raised[row, col] == pytest.approx(result["stats"]["crests"][0]["abutment_m"])
        assert raised[row, col] > WATER + DAM_FREEBOARD_M - 1e-9

    def test_keep_is_never_raised(self, transformer):
        ground = _valley()
        keep = np.zeros(ground.shape, dtype=bool)
        col, row = _px(256.0, 256.0)
        keep[row - 3:row + 4, col - 3:col + 4] = True
        raised, _ = raise_dams(ground, _fc(_dam(transformer, LINE)), transformer, CELL,
                               levels=_levels(), keep=keep)
        assert (raised[keep] == ground[keep]).all()
        assert raised[row, col + 10] > ground[row, col + 10]

    def test_no_dam_no_change(self, transformer):
        ground = _valley()
        out, result = raise_dams(ground, _fc(), transformer, CELL)
        assert result is None and out is ground
        off_map = [(-500.0, -500.0), (-400.0, -500.0)]
        out, result = raise_dams(ground, _fc(_dam(transformer, off_map)), transformer, CELL)
        assert result is None


class TestHeightmapStep:
    def test_step_raises_and_reports(self, transformer):
        ground = _valley()
        result = _raise_dams_step(
            ground, _fc(_dam(transformer, LINE)), transformer, {"warped_to_terrain": True},
            CELL, _levels(), None, None, None,
        )
        assert result is not None
        assert result["elevation"][result["crest"]].min() == pytest.approx(8.0)
        assert result["stats"]["raised"] == 1

    def test_step_needs_the_terrain_raster(self, transformer):
        ground = _valley()
        assert _raise_dams_step(
            ground, _fc(_dam(transformer, LINE)), transformer, {}, CELL,
            None, None, None, None,
        ) is None
        assert _raise_dams_step(ground, None, transformer, {"warped_to_terrain": True},
                                CELL, None, None, None, None) is None

    def test_step_never_fails_the_run(self, transformer, monkeypatch):
        import services.dams as dams

        def boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(dams, "raise_dams", boom)
        assert _raise_dams_step(
            _valley(), _fc(_dam(transformer, LINE)), transformer, {"warped_to_terrain": True},
            CELL, None, None, None, None,
        ) is None


# --- surface masks ----------------------------------------------------------

W = H = 128
SBOX = (13.0, 55.0, 13.004, 55.0023)


def _lng(col):
    return SBOX[0] + col / W * (SBOX[2] - SBOX[0])


def _lat(row):
    return SBOX[3] - row / H * (SBOX[3] - SBOX[1])


def _surfaces(tmp_path, **kw):
    ring = [[_lng(40), _lat(0)], [_lng(80), _lat(0)], [_lng(80), _lat(H)],
            [_lng(40), _lat(H)], [_lng(40), _lat(0)]]
    river = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
             "properties": {"natural": "water", "water_type": "river"}}
    osm = {"roads": _fc(), "water": _fc(river), "forests": _fc(),
           "buildings": _fc(), "land_use": _fc()}
    elevation = np.full((H, W), 50.0)
    smg.generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=SBOX, cell_size_m=2.0,
        output_dir=tmp_path, country_code="SE", grass_variety=False, **kw,
    )
    out = {}
    for name in ("grass", "gravel"):
        p = tmp_path / f"surface_{name}.png"
        out[name] = (np.array(Image.open(p).convert("L")) if p.exists()
                     else np.zeros((H, W), dtype=np.uint8))
    return out


class TestSurfaces:
    def _masks(self):
        reshaped = np.zeros((H, W), dtype=bool)
        reshaped[56:72, 30:90] = True
        crest = np.zeros((H, W), dtype=bool)
        crest[62:66, 30:90] = True
        return crest, reshaped

    def test_without_the_dam_the_river_is_its_gravel_bed(self, tmp_path):
        # #695: the bed under water is gravel (it took the default layer).
        out = _surfaces(tmp_path)
        assert out["grass"][64, 60] == 0 and out["gravel"][64, 60] == 255
        assert out["grass"][64, 10] == 255

    def test_dam_top_is_gravel_and_slopes_are_land(self, tmp_path):
        crest, reshaped = self._masks()
        out = _surfaces(tmp_path, dam_crest=crest, dam_reshaped=reshaped)
        # The top, inside the river polygon: gravel.
        assert out["gravel"][64, 60] == 255
        # The slopes inside the polygon: painted, not left to the default.
        assert int(out["grass"][58, 60]) + int(out["gravel"][58, 60]) == 255
        # The rest of the river is its gravel bed (#695).
        assert out["grass"][20, 60] == 0 and out["gravel"][20, 60] == 255


# --- the small buildings at a dam (owner, 2026-12-17: "Ta bort") ------------

# The owner's SE_59N_15E dam (OSM way 218440492) and the Lantmäteriet
# footprints beside it.
DAM_WAY = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
    [14.899246, 59.2175878], [14.8993562, 59.2175878],
    [14.8994843, 59.2176792], [14.8997811, 59.2178911]]},
    "properties": {"osm_id": 218440492, "kind": "line"}}
HUT = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[
    [14.899572886, 59.21757901], [14.899639053, 59.217624161],
    [14.899545672, 59.217660145], [14.899479488, 59.217614994],
    [14.899572886, 59.21757901]]]},
    "properties": {"osm_id": "f850544d", "building_type": "outbuilding"}}      # 42 m², 3.9 m off
SHED = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[
    [14.899705287, 59.217437672], [14.899592604, 59.217539009],
    [14.899295817, 59.217452263], [14.899408518, 59.217350926],
    [14.899705287, 59.217437672]]]},
    "properties": {"osm_id": "1b4c6889", "building_type": "outbuilding"}}      # 253 m², 11 m off


def _shifted(feature, dlon=0.0, dlat=0.0, scale=1.0):
    ring = feature["geometry"]["coordinates"][0]
    cx = sum(c[0] for c in ring[:-1]) / (len(ring) - 1)
    cy = sum(c[1] for c in ring[:-1]) / (len(ring) - 1)
    moved = [[cx + (x - cx) * scale + dlon, cy + (y - cy) * scale + dlat] for x, y in ring]
    return {**feature, "geometry": {"type": "Polygon", "coordinates": [moved]}}


class TestBuildingsAtDams:
    def test_the_owners_hut_goes_and_the_shed_stays(self):
        from services.dams import drop_buildings_at_dams

        kept, dropped = drop_buildings_at_dams(_fc(HUT, SHED), _fc(DAM_WAY))
        assert [f["properties"]["osm_id"] for f in dropped] == ["f850544d"]
        assert [f["properties"]["osm_id"] for f in kept["features"]] == ["1b4c6889"]

    def test_a_large_building_at_a_dam_stays(self):
        from services.dams import drop_buildings_at_dams

        big = _shifted(HUT, scale=2.0)       # 4 x 42 m², still touching the band
        _, dropped = drop_buildings_at_dams(_fc(big), _fc(DAM_WAY))
        assert dropped == []

    def test_a_small_building_further_off_stays(self):
        from services.dams import drop_buildings_at_dams

        away = _shifted(HUT, dlon=0.0002)    # ~11 m further east
        kept, dropped = drop_buildings_at_dams(_fc(away), _fc(DAM_WAY))
        assert dropped == [] and len(kept["features"]) == 1

    def test_no_dams_no_change(self):
        from services.dams import drop_buildings_at_dams

        buildings = _fc(HUT)
        kept, dropped = drop_buildings_at_dams(buildings, _fc())
        assert kept is buildings and dropped == []

    def test_extract_step_leaves_the_hut_out(self):
        from services.map_generator import step_extract_buildings

        osm = {"buildings": _fc(HUT, SHED), "dams": _fc(DAM_WAY), "roads": _fc()}
        result = step_extract_buildings(osm, "SE")
        assert len(osm["buildings"]["features"]) == 1
        assert len(result["buildings"]) == 1


# --- the dam's power station (#624, owner 2026-12-19: remove it) ------------

# OSM way 218440490, the same outline as SHED (Lantmäteriet 1b4c6889): the
# hydro power station at the foot of the owner's dam.
STATION_TAGS = {"building": "industrial", "power": "generator",
                "generator:source": "hydro", "generator:method": "water-storage"}


def _station_osm_feature(tags=STATION_TAGS):
    from services.osm_service import _process_building_elements

    ring = SHED["geometry"]["coordinates"][0]
    element = {"type": "way", "id": 218440490, "tags": dict(tags),
               "geometry": [{"lon": x, "lat": y} for x, y in ring]}
    (feature,) = _process_building_elements([element])
    return feature


def _lm(feature, **props):
    return {**feature, "properties": {
        "name": "", "height": 0, "lm_purpose": "Komplementbyggnad;", **feature["properties"], **props}}


class TestPowerStationAtADam:
    def test_osm_keeps_the_power_tag_only_when_tagged(self):
        assert _station_osm_feature()["properties"]["power"] == "generator"
        assert "power" not in _station_osm_feature({"building": "industrial"})["properties"]

    def test_lantmateriet_borrows_the_power_tag(self):
        from services.lantmateriet import byggnader_service as bs

        fc, _ = bs.merge_with_osm(_fc(_lm(SHED), _lm(HUT)), _fc(_station_osm_feature()), None)
        by_id = {f["properties"]["osm_id"]: f["properties"] for f in fc["features"]}
        assert by_id["1b4c6889"]["power"] == "generator"
        assert by_id["1b4c6889"]["building_type"] == "outbuilding"   # still LM's type
        assert "power" not in by_id["f850544d"]

    def test_the_station_goes_whatever_its_size(self):
        from services.dams import drop_buildings_at_dams
        from services.lantmateriet import byggnader_service as bs

        merged, _ = bs.merge_with_osm(_fc(_lm(SHED)), _fc(_station_osm_feature()), None)
        # Guard: the same footprint without the tag stays (the 100 m² gate).
        kept, dropped = drop_buildings_at_dams(_fc(_lm(SHED)), _fc(DAM_WAY))
        assert dropped == [] and len(kept["features"]) == 1
        kept, dropped = drop_buildings_at_dams(merged, _fc(DAM_WAY))
        assert [f["properties"]["osm_id"] for f in dropped] == ["1b4c6889"]
        assert kept["features"] == []

    def test_a_power_plant_goes_too(self):
        from services.dams import drop_buildings_at_dams

        _, dropped = drop_buildings_at_dams(_fc(_lm(SHED, power="plant")), _fc(DAM_WAY))
        assert len(dropped) == 1

    def test_another_power_value_stays(self):
        from services.dams import drop_buildings_at_dams

        _, dropped = drop_buildings_at_dams(_fc(_lm(SHED, power="substation")), _fc(DAM_WAY))
        assert dropped == []

    def test_a_station_away_from_the_dam_stays(self):
        """A generator building elsewhere on the map (a farm's biogas shed, a
        wind farm's hall) is not the dam's: the rule is 'at a dam'."""
        from config.dams import DAM_POWER_BUILDING_CLEAR_M
        from services.dams import drop_buildings_at_dams

        away = _shifted(_lm(SHED, power="generator"), dlat=-0.0005)     # ~55 m south
        assert DAM_POWER_BUILDING_CLEAR_M < 50.0
        kept, dropped = drop_buildings_at_dams(_fc(away), _fc(DAM_WAY))
        assert dropped == [] and len(kept["features"]) == 1

    def test_a_farm_outbuilding_of_the_same_size_stays(self):
        """253 m² of outbuilding with no power tag is a barn, at the dam or
        anywhere else."""
        from services.dams import drop_buildings_at_dams

        farm = _shifted(_lm(SHED), dlon=0.01)
        kept, dropped = drop_buildings_at_dams(_fc(_lm(SHED), farm), _fc(DAM_WAY))
        assert dropped == [] and len(kept["features"]) == 2

    def test_extract_step_leaves_the_station_out(self):
        from services.lantmateriet import byggnader_service as bs
        from services.map_generator import step_extract_buildings

        farm = _shifted(_lm(SHED, osm_id="farm"), dlon=0.01)
        merged, _ = bs.merge_with_osm(_fc(_lm(SHED), farm), _fc(_station_osm_feature()), None)
        osm = {"buildings": merged, "dams": _fc(DAM_WAY), "roads": _fc()}
        result = step_extract_buildings(osm, "SE")
        assert [b["osm_id"] for b in result["buildings"]] == ["farm"]
        # No industrial prefab was invented for it: the farm twin is a barn.
        assert result["buildings"][0]["building_type"] == "outbuilding"
