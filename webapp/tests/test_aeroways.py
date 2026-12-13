"""Runways and taxiways (#390): fetched, built as concrete runway generators,
levelled with a runway's grade, painted, and kept apart from the roads."""

from __future__ import annotations

import numpy as np
import pytest

from config.roads import (
    AEROWAY_BED_PROFILE_SIGMA_M,
    PREFAB_GUIDS,
    ROAD_PREFAB_GEOMETRY,
    ROAD_SURFACE_PROP,
    ROAD_WIDTH_PROP,
    aeroway_prefab,
    fully_qualified_road_prefab,
    road_entity_lines,
)
from services.aeroways import aeroway_road_features, merge_aeroways_into_roads
from services.coordinate_transformer import CoordinateTransformer
from services.osm_service import (
    CATEGORY_SELECTORS, _process_aeroway_elements, split_elements_by_category,
)
from services.road_bed import build_road_bed
from services.road_processor import (
    build_network, classify_road_features, feature_built_width_m, select_road_prefab,
)
from services.road_topology import snap_junctions
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 1025                     # a 2048 m terrain
SIZE = (2048.0, 2048.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _way(osm_id, aeroway, coords, **tags):
    return {
        "type": "way", "id": osm_id,
        "tags": {"aeroway": aeroway, **tags},
        "geometry": [{"lon": lon, "lat": lat} for lon, lat in coords],
    }


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _runway_feature(transformer, points_xz, aeroway="runway", **props):
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points_xz]
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"osm_id": 1, "aeroway": aeroway, "surface": "", "width": "",
                       "area": "", **props},
    }


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

class TestFetch:
    def test_selector_asks_for_runways_and_taxiways(self):
        body = " ".join(CATEGORY_SELECTORS["aeroways"])
        assert 'way["aeroway"~"^(runway|taxiway)$"]' in body

    def test_split_puts_runways_in_their_category_only(self):
        elements = [
            _way(1, "runway", [(16.0, 59.0), (16.01, 59.0)]),
            _way(2, "taxiway", [(16.0, 59.0), (16.01, 59.0)]),
            _way(3, "apron", [(16.0, 59.0), (16.01, 59.0)]),
            {"type": "node", "id": 4, "tags": {"aeroway": "runway"}, "lat": 59, "lon": 16},
            _way(5, "hangar", [(16.0, 59.0), (16.01, 59.0)]),
            {"type": "relation", "id": 6, "tags": {"aeroway": "apron"}, "members": []},
            {"type": "node", "id": 7, "tags": {"aeroway": "apron"}, "lat": 59, "lon": 16},
        ]
        buckets = split_elements_by_category(elements, ("aeroways", "roads"))
        # #452/#425: aprons too, as ways and relations, never as nodes.
        assert [e["id"] for e in buckets["aeroways"]] == [1, 2, 3, 6]
        assert buckets["roads"] == []

    def test_selector_asks_for_the_aerodrome_and_aprons_as_areas(self):
        body = " ".join(CATEGORY_SELECTORS["aeroways"])
        assert 'way["aeroway"~"^(aerodrome|apron)$"]' in body
        assert 'relation["aeroway"~"^(aerodrome|apron)$"]' in body

    def test_processed_as_lines_with_the_deciding_tags(self):
        feats = _process_aeroway_elements([
            _way(7, "runway", [(16.0, 59.0), (16.01, 59.0)], surface="asphalt",
                 width="45", ref="09/27"),
        ])
        assert len(feats) == 1
        props = feats[0]["properties"]
        assert feats[0]["geometry"]["type"] == "LineString"
        assert (props["aeroway"], props["surface"], props["width"], props["ref"]) == (
            "runway", "asphalt", "45", "09/27",
        )


# ---------------------------------------------------------------------------
# Which ones are built
# ---------------------------------------------------------------------------

class TestWhichAreBuilt:
    def test_paved_and_untagged_kept_grass_and_outline_left_out(self, transformer):
        line = [(100.0, 100.0), (900.0, 100.0)]
        coll = _fc(
            _runway_feature(transformer, line, surface="asphalt"),
            _runway_feature(transformer, line, aeroway="taxiway"),
            _runway_feature(transformer, line, surface="grass"),
            _runway_feature(transformer, line, area="yes"),
        )
        feats, stats = aeroway_road_features(coll)
        assert len(feats) == 2
        assert stats == {"runway": 1, "taxiway": 1, "unpaved": 1, "area": 1}
        assert [f["properties"]["highway"] for f in feats] == ["runway", "taxiway"]

    def test_merge_adds_to_roads_and_drops_the_category(self, transformer):
        road = {"type": "Feature", "geometry": {"type": "LineString",
                "coordinates": [[16.0, 59.0], [16.01, 59.0]]},
                "properties": {"highway": "residential"}}
        osm = {"roads": _fc(road), "aeroways": _fc(
            _runway_feature(transformer, [(100.0, 100.0), (900.0, 100.0)]),
        )}
        stats = merge_aeroways_into_roads(osm)
        assert "aeroways" not in osm
        assert stats["runway"] == 1
        assert [f["properties"]["highway"] for f in osm["roads"]["features"]] == [
            "residential", "runway",
        ]

    def test_map_without_runways_is_unchanged(self):
        osm = {"roads": _fc()}
        merge_aeroways_into_roads(osm)
        assert osm == {"roads": _fc()}


# ---------------------------------------------------------------------------
# Classified and written as a runway generator
# ---------------------------------------------------------------------------

class TestClassification:
    # #425: width from the tag. The 20 or 40 m prefab, built at the tagged
    # width within its range (AEROWAY_WIDTH_RANGE_M); never the 60 m one.
    @pytest.mark.parametrize("width,prefab,built", [
        ("", "RG_Runway_40m", 40.0), ("23", "RG_Runway_20m", 23.0),
        ("29.9", "RG_Runway_20m", 29.9), ("30", "RG_Runway_40m", 30.0),
        ("45", "RG_Runway_40m", 45.0), ("60", "RG_Runway_40m", 60.0),
        ("75", "RG_Runway_40m", 60.0), ("8", "RG_Runway_20m", 10.0),
    ])
    def test_runway_prefab_by_width(self, transformer, width, prefab, built):
        feats, _ = aeroway_road_features(_fc(_runway_feature(
            transformer, [(100.0, 100.0), (900.0, 100.0)], width=width,
        )))
        classified = classify_road_features(_fc(*feats), None, "SE")["features"][0]
        props = classified["properties"]
        assert props[ROAD_SURFACE_PROP] == "concrete"
        assert select_road_prefab("runway", "concrete", props[ROAD_WIDTH_PROP]) == prefab
        assert feature_built_width_m(classified) == pytest.approx(built)

    def test_taxiway_defaults_to_twenty_metres(self, transformer):
        feats, _ = aeroway_road_features(_fc(_runway_feature(
            transformer, [(100.0, 100.0), (900.0, 100.0)], aeroway="taxiway",
        )))
        classified = classify_road_features(_fc(*feats), None, "SE")["features"][0]
        assert feature_built_width_m(classified) == 20.0

    def test_no_ditch_beside_a_runway(self, transformer):
        feats, _ = aeroway_road_features(_fc(_runway_feature(
            transformer, [(100.0, 100.0), (900.0, 100.0)],
        )))
        classified = classify_road_features(_fc(*feats), None, "SE")["features"][0]
        assert classified["properties"]["ditch"] is False

    def test_paths_and_guids_from_the_game(self):
        # resourceDatabase.rdb, game 1.9: the PrefabLibrary entries.
        assert fully_qualified_road_prefab("RG_Runway_40m") == (
            "{2A7E54E286DE00A7}PrefabLibrary/DefaultLibrary/Generators/Roads/"
            "Concrete/RG_Runway_40m.et"
        )
        assert PREFAB_GUIDS["RG_Runway_20m"] == "97AE0665F9C51CB9"
        assert PREFAB_GUIDS["RG_Runway_60m"] == "809E3A39348EE6DC"

    def test_written_built_like_a_road(self):
        """#425: the form an importer-built layer saved (golden Karlstad,
        Workbench 1.9.0.42): the prefab child's ID, every point named anew."""
        lines = road_entity_lines("RG_Runway_40m", ["0 0 0", "100 0 0"], 40.0, "R")
        assert lines is not None
        text = "\n".join(lines)
        assert 'ID "54C4E8573F9B873B"' in text
        assert text.count("ShapePoint") == 2
        assert "Width 40" in text
        lines20 = road_entity_lines("RG_Runway_20m", ["0 0 0", "50 0 0"], 20.0, "T")
        assert 'ID "54C4E85735D57C97"' in "\n".join(lines20)

    def test_60m_runway_still_generator_only(self):
        # Its child carries coords and angles of its own; no saved build seen.
        assert road_entity_lines("RG_Runway_60m", ["0 0 0", "100 0 0"], 60.0, "R") is None

    def test_tagged_width_is_written_as_road_width_wider_or_narrower(self):
        # #425, vanilla's own practice (Arland: RG_Runway_40m at RoadWidth 43).
        from config.roads import road_width_override_m
        assert road_width_override_m("RG_Runway_40m", 45.0) == 45.0
        assert road_width_override_m("RG_Runway_40m", 30.0) == 30.0
        assert road_width_override_m("RG_Runway_40m", 40.0) is None
        assert road_width_override_m("RG_Runway_20m", 23.0) == 23.0
        lines = road_entity_lines("RG_Runway_40m", ["0 0 0", "100 0 0"], 45.0, "R")
        assert "Width 45" in "\n".join(lines)

    def test_aeroway_prefab_ignores_nonsense(self):
        assert aeroway_prefab("wide") == "RG_Runway_40m"
        assert aeroway_prefab(float("nan")) == "RG_Runway_40m"


# ---------------------------------------------------------------------------
# Aprons (#425)
# ---------------------------------------------------------------------------

_SQUARE = [(16.0, 59.0), (16.002, 59.0), (16.002, 59.001), (16.0, 59.001), (16.0, 59.0)]


class TestAprons:
    def test_closed_way_becomes_a_polygon(self):
        feats = _process_aeroway_elements([_way(8, "apron", _SQUARE, surface="concrete")])
        assert len(feats) == 1
        assert feats[0]["geometry"]["type"] == "Polygon"
        assert feats[0]["properties"]["aeroway"] == "apron"

    def test_open_way_is_dropped(self):
        assert _process_aeroway_elements([_way(9, "apron", _SQUARE[:-1])]) == []

    def test_merge_keeps_paved_aprons_apart_from_the_roads(self):
        feats = _process_aeroway_elements([
            _way(10, "apron", _SQUARE),
            _way(11, "apron", _SQUARE, surface="grass"),
            _way(12, "runway", [(16.0, 59.0), (16.01, 59.0)]),
        ])
        osm = {"aeroways": _fc(*feats), "roads": _fc()}
        stats = merge_aeroways_into_roads(osm)
        assert stats["apron"] == 1 and stats["runway"] == 1
        assert [f["properties"]["osm_id"] for f in osm["aprons"]["features"]] == [10]
        assert all(f["properties"].get("highway") == "runway" for f in osm["roads"]["features"])

    def test_no_apron_leaves_no_category(self):
        osm = {"aeroways": _fc(*_process_aeroway_elements([
            _way(12, "runway", [(16.0, 59.0), (16.01, 59.0)]),
        ])), "roads": _fc()}
        merge_aeroways_into_roads(osm)
        assert "aprons" not in osm

    def test_aprons_are_painted_concrete(self, tmp_path):
        """The concrete mask covers an apron (#425), and is empty without it
        (the guard is checked against the populated case first). No apron
        pixel is left as asphalt."""
        from services.surface_mask_generator import generate_surface_masks

        bounds = (16.0, 59.0, 16.004, 59.002)
        elevation = np.full((65, 65), 50.0)
        apron = _process_aeroway_elements([_way(13, "apron", [
            (16.001, 59.0005), (16.003, 59.0005), (16.003, 59.0015),
            (16.001, 59.0015), (16.001, 59.0005),
        ])])

        def run(osm):
            out = tmp_path / str(len(list(tmp_path.iterdir())))
            out.mkdir()
            return generate_surface_masks(
                elevation, osm, bounds, cell_size_m=2.0, output_dir=out,
                country_code="SE", centre_lat=59.0,
            )

        with_apron = run({"aprons": _fc(*apron)})
        without = run({})
        assert with_apron is not None and without is not None

        def pct(result, surface):
            return result["coverage"]["per_surface"].get(surface, {}).get("any_coverage_pct", 0)

        assert pct(with_apron, "concrete") > 20.0
        assert pct(with_apron, "asphalt") == 0
        assert pct(without, "concrete") == 0


# ---------------------------------------------------------------------------
# Kept apart from the roads at junction snapping
# ---------------------------------------------------------------------------

class TestJunctions:
    def test_road_end_beside_a_runway_is_not_snapped_onto_it(self):
        runway = {"type": "Feature", "properties": {"highway": "runway"},
                  "geometry": {"type": "LineString",
                               "coordinates": [[16.000, 59.0], [16.010, 59.0]]}}
        # A service road ending ~6 m north of the runway's vertex.
        road = {"type": "Feature", "properties": {"highway": "service"},
                "geometry": {"type": "LineString",
                             "coordinates": [[16.005, 59.002], [16.010, 59.00005]]}}
        assert snap_junctions([runway, road]) == 0
        assert road["geometry"]["coordinates"][-1] == [16.010, 59.00005]

    def test_taxiway_end_is_snapped_onto_the_runway(self):
        # Control for the test above: a taxiway is airside and does snap.
        runway = {"type": "Feature", "properties": {"highway": "runway"},
                  "geometry": {"type": "LineString",
                               "coordinates": [[16.000, 59.0], [16.010, 59.0]]}}
        taxi = {"type": "Feature", "properties": {"highway": "taxiway"},
                "geometry": {"type": "LineString",
                             "coordinates": [[16.005, 59.002], [16.010, 59.00005]]}}
        assert snap_junctions([runway, taxi]) == 1
        assert taxi["geometry"]["coordinates"][-1] == [16.010, 59.0]


# ---------------------------------------------------------------------------
# The bed: level across, a runway's grade along
# ---------------------------------------------------------------------------

def _rolling():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    x, z = cols * CELL, (N - 1 - rows) * CELL
    # 2 m bumps every ~60 m along x, and a fall of 10 % across (z).
    return 100.0 + 2.0 * np.sin(x / 10.0) + 0.10 * z


class TestRunwayBed:
    def _bed(self, transformer):
        feats, _ = aeroway_road_features(_fc(_runway_feature(
            transformer, [(x, 1000.0) for x in range(200, 1850, 25)], width="45",
        )))
        network = build_network(_fc(*feats), None, "SE")
        return build_road_bed(_rolling(), network, transformer, CELL)

    def test_the_fixture_is_bumpy_along_the_runway(self):
        xs = np.arange(400.0, 1650.0, 1.0)
        line = sample_surface_local(_rolling(), xs, np.full_like(xs, 1000.0), SIZE)
        assert line.max() - line.min() > 3.5

    def test_smooth_along_and_level_across(self, transformer):
        after, stats = self._bed(transformer)
        assert stats is not None and stats["roads"] == 1
        xs = np.arange(400.0, 1650.0, 1.0)
        centre = sample_surface_local(after, xs, np.full_like(xs, 1000.0), SIZE)
        # Along: the 2 m bumps are gone, the grade stays under 1 %.
        grade = np.abs(np.diff(centre))
        assert grade.max() < 0.01
        # Across the 40 m built width the ground is level.
        for dz in (-20.0, -10.0, 10.0, 20.0):
            side = sample_surface_local(after, xs, np.full_like(xs, 1000.0 + dz), SIZE)
            assert np.abs(side - centre).max() < 0.05, dz

    def test_a_road_at_this_sigma_would_follow_the_bumps(self, transformer):
        # Control: the same line as a road keeps the ground's bumps, so the
        # test above measures the runway's own grade.
        assert AEROWAY_BED_PROFILE_SIGMA_M > 100.0
        road = _runway_feature(transformer, [(x, 1000.0) for x in range(200, 1850, 25)])
        road["properties"] = {"highway": "primary", "surface": "asphalt", "width": "12"}
        network = build_network(_fc(road), None, "SE")
        after, _ = build_road_bed(_rolling(), network, transformer, CELL)
        xs = np.arange(400.0, 1650.0, 1.0)
        centre = sample_surface_local(after, xs, np.full_like(xs, 1000.0), SIZE)
        assert centre.max() - centre.min() > 3.0


# ---------------------------------------------------------------------------
# Painted
# ---------------------------------------------------------------------------

def _fresh(tmp_path):
    out = tmp_path / "again"
    out.mkdir(parents=True)
    return out


class TestPaint:
    @staticmethod
    def _osm(*roads):
        from tests.test_surface_mask_generator import _empty_collection
        return {
            "roads": {"type": "FeatureCollection", "features": list(roads)},
            "water": _empty_collection(),
            "forests": _empty_collection(),
            "buildings": _empty_collection(),
            "land_use": _empty_collection(),
        }

    def test_a_runway_is_painted_concrete_across_its_built_width(self, tmp_path):
        """On the mask generator's 1 m test grid a 20 m taxiway is full
        concrete weight across 20 cells (#425; #464: its exact width, where
        the line paint drew 21), and none of it is asphalt."""
        from tests.test_surface_mask_generator import _road_feature, _run_and_load

        taxiway = _road_feature(15.001, 58.0015, 15.004, "taxiway")
        taxiway["properties"]["aeroway"] = "taxiway"
        osm = self._osm(taxiway)
        concrete = _run_and_load(osm, tmp_path, "concrete")
        column = concrete[:, concrete.shape[1] // 2]
        assert int((column == 255).sum()) == 20
        asphalt = _run_and_load(osm, _fresh(tmp_path), "asphalt")
        assert int(asphalt.max()) == 0

    def test_a_road_stays_asphalt(self, tmp_path):
        """The control: the same line as a road is asphalt, and no concrete."""
        from tests.test_surface_mask_generator import _road_feature, _run_and_load

        road = _road_feature(15.001, 58.0015, 15.004, "primary")
        osm = self._osm(road)
        asphalt = _run_and_load(osm, tmp_path, "asphalt")
        assert int((asphalt[:, asphalt.shape[1] // 2] == 255).sum()) > 0
        concrete = _run_and_load(osm, _fresh(tmp_path), "concrete")
        assert concrete is None or int(concrete.max()) == 0


class TestStampAirfieldConcrete:
    def test_paves_the_airfield_and_gives_its_fringe_back(self):
        """Inside the airfield: concrete 255 and nothing else, whatever was
        there (#464). The road paint's fade beside it goes back to the grass
        there, not to the project's default surface; a road's own fade
        stays. Outside the airfield every pixel sums to what it did."""
        from services.surface_mask_generator import stamp_airfield_concrete

        asphalt = np.zeros((9, 20), np.uint8)
        asphalt[:, 2:18] = 255          # a road across, and on into the airfield
        asphalt[:, 1] = asphalt[:, 18] = 128   # its one-cell fade
        asphalt[4, 12] = 128            # a crack in the old line paint...
        meadow = np.zeros_like(asphalt)
        meadow[4, 12] = 127             # ...with grass through it
        grass = (255 - asphalt - meadow).astype(np.uint8)
        airfield = np.zeros_like(asphalt, bool)
        airfield[:, 10:18] = True
        road = np.zeros_like(asphalt, bool)
        road[:, 1:10] = True            # the road's paint, fade included
        masks = {"asphalt": asphalt.copy(), "grass": grass.copy(), "meadow": meadow.copy()}
        concrete = stamp_airfield_concrete(masks, airfield, keep_asphalt=road)
        assert (concrete[:, 10:18] == 255).all() and (concrete[:, :10] == 0).all()
        assert (concrete[:, 18:] == 0).all()
        for name in masks:
            assert int(masks[name][:, 10:18].max()) == 0, name
        # The road and its fade are asphalt still...
        assert (masks["asphalt"][:, 2:10] == 255).all() and (masks["asphalt"][:, 1] == 128).all()
        # ...the airfield's fade is grass now.
        assert int(masks["asphalt"][:, 18].max()) == 0 and (masks["grass"][:, 18] == 255).all()
        total = sum(m.astype(int) for m in masks.values()) + concrete
        assert (total == 255).all()

    def test_no_airfield_changes_nothing(self):
        from services.surface_mask_generator import stamp_airfield_concrete

        asphalt = np.full((4, 4), 200, np.uint8)
        masks = {"asphalt": asphalt.copy(), "grass": np.full((4, 4), 55, np.uint8)}
        concrete = stamp_airfield_concrete(masks, np.zeros((4, 4), bool))
        assert int(concrete.max()) == 0 and (masks["asphalt"] == asphalt).all()

    def test_the_block_merge_never_takes_the_concrete(self):
        """A block over the five-surface limit drops a weaker surface; the
        concrete is weakest there (one cell of it), and still stays."""
        from services.surface_mask_generator import auto_merge_violations

        masks = {n: np.zeros((8, 8), np.uint8) for n in
                 ("grass", "concrete", "asphalt", "meadow", "crop", "dirt", "rock")}
        masks["grass"][:] = 100
        masks["concrete"][0, 0] = 60
        for i, n in enumerate(("asphalt", "meadow", "crop", "dirt", "rock")):
            masks[n][1 + i, :] = 200
        auto_merge_violations(masks, block_size=8, threshold=1, default_surface="grass")
        assert int(masks["concrete"][0, 0]) == 60
        assert sum(int(masks[n].max()) == 0 for n in ("asphalt", "meadow", "crop", "dirt", "rock")) == 1


def _line(coords, highway, width=None):
    props = {"highway": highway}
    if width:
        props["width"] = width
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


class TestAirfieldZone:
    """services.airfield_paint on a 600 x 600 px grid of 2 m cells."""
    BBOX = (0.0, 0.0, 1.0, 1.0)
    N = 600

    def _runway(self, segments):
        t = np.linspace(0.0, 1.0, segments + 1)
        return _line([[0.15 + 0.6 * a, 0.2 + 0.37 * a] for a in t], "runway")

    def _zone(self, lines=(), aprons=(), width_m=46.0):
        from services.airfield_paint import airfield_zone
        return airfield_zone(list(lines), list(aprons), self.BBOX, self.N, self.N, 2.0,
                             lambda f: width_m)

    @staticmethod
    def _holes(mask):
        from scipy import ndimage
        core = ndimage.binary_erosion(ndimage.binary_closing(mask, iterations=2), iterations=2)
        return int((core & ~mask).sum())

    def test_a_densified_runway_has_no_cracks(self):
        """A runway of 40 short segments, diagonal. The road paint's line
        drawing leaves cracks across it at the joins (the control: the test
        sees them); the airfield shape has none."""
        from services.road_bed import half_width_px
        from services.utils.rasterize import rasterize_lines_per_feature_width

        runway = self._runway(40)
        lines = rasterize_lines_per_feature_width(
            {"features": [runway]}, self.N, self.N, self.BBOX,
            lambda f: half_width_px(46.0, 2.0),
        ).astype(bool)
        assert self._holes(lines) > 0
        zone = self._zone([runway])
        assert zone.sum() > 0 and self._holes(zone) == 0

    def test_edges_are_straight(self):
        """Each edge of the diagonal runway stays within a cell of the line
        it should follow, and the width is the built width."""
        zone = self._zone([self._runway(40)])
        # Across the runway, column by column in its middle: the top and the
        # bottom painted row of each column.
        top, bottom = [], []
        for c in range(220, 400):
            rows = np.nonzero(zone[:, c])[0]
            top.append(rows.min())
            bottom.append(rows.max())
        for edge in (np.array(top), np.array(bottom)):
            x = np.arange(len(edge))
            resid = edge - np.polyval(np.polyfit(x, edge, 1), x)
            assert np.abs(resid).max() <= 1.0
        # 46 m across the line = 23 cells perpendicular; vertically more.
        slope = 0.37 / 0.6
        assert abs(np.median(np.array(bottom) - np.array(top) + 1) - 23 * np.hypot(1, slope)) <= 1.5

    def test_a_runway_end_is_square_and_a_taxiway_end_round(self):
        from shapely.geometry import box
        from services.airfield_paint import airfield_geometry

        rw = _line([[0.2, 0.5], [0.8, 0.5]], "runway")
        tw = _line([[0.2, 0.3], [0.8, 0.3]], "taxiway")
        g = airfield_geometry([rw], [], self.BBOX, self.N, self.N, 2.0, lambda f: 46.0)
        # Ends at x = 120 and 480 px: square, nothing beyond.
        assert g.bounds[0] == pytest.approx(120, abs=0.01) and g.bounds[2] == pytest.approx(480, abs=0.01)
        assert g.intersection(box(118, 280, 121, 320)).area == pytest.approx(1 * 23, rel=0.05)
        t = airfield_geometry([tw], [], self.BBOX, self.N, self.N, 2.0, lambda f: 46.0)
        assert t.bounds[0] < 110

    def test_a_small_grass_island_is_paved_and_an_infield_kept(self):
        """A taxiway loop round 20 x 20 m of grass (a hole like the two at
        the owner's runway ends, 487 and 614 m^2) is paved; one round
        100 x 100 m is an infield, as Arland has, and stays grass."""
        def loop(x0, y0, side_px):
            d = side_px / self.N
            pts = [[x0, y0], [x0 + d, y0], [x0 + d, y0 + d], [x0, y0 + d], [x0, y0]]
            return _line(pts, "taxiway")

        small = loop(0.2, 0.2, 10 + 10)     # 20 px between centre lines; 10 m wide
        big = loop(0.5, 0.5, 60)            # 60 px = 120 m between centre lines
        zone = self._zone([small, big], width_m=10.0)
        # Row 0 is north: (x, y) = (0.2, 0.2) is row 480, column 120.
        assert zone[480 - 10, 120 + 10]       # paved
        assert not zone[300 - 30, 300 + 30]   # grass

    def test_an_apron_is_paved(self):
        apron = {"type": "Feature", "properties": {"aeroway": "apron"},
                 "geometry": {"type": "Polygon", "coordinates": [[
                     [0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2], [0.1, 0.1]]]}}
        zone = self._zone([], [apron])
        assert zone[510, 90] and int(zone.sum()) == pytest.approx(60 * 60, rel=0.02)

    def test_nothing_to_pave(self):
        assert not self._zone().any()


class TestPavedRunwayInTheMasks:
    def test_a_diagonal_runway_is_solid_hard_edged_concrete(self, tmp_path):
        """Through the whole mask generator: a densified diagonal runway is
        concrete 255 on every cell it covers and 0 off it (#464), and no other
        surface shows anywhere on it."""
        from tests.test_surface_mask_generator import _run_and_load
        from scipy import ndimage

        t = np.linspace(0.0, 1.0, 31)
        runway = _line([[15.0005 + 0.004 * a, 58.0005 + 0.002 * a] for a in t], "runway", "30")
        runway["properties"]["aeroway"] = "runway"
        osm = TestPaint._osm(runway)
        concrete = _run_and_load(osm, tmp_path, "concrete")
        assert int((concrete == 255).sum()) > 2000
        assert set(np.unique(concrete).tolist()) <= {0, 255}
        paved = concrete == 255
        core = ndimage.binary_erosion(ndimage.binary_closing(paved, iterations=3), iterations=3)
        assert int((core & ~paved).sum()) == 0
        for surface in ("grass", "asphalt", "meadow", "pine_floor"):
            other = _run_and_load(osm, _fresh(tmp_path / surface), surface)
            assert int(other[paved].max()) == 0, surface


class TestTaxiwayMeetsRunway:
    """On the Hamar test map a taxiway met the runway with a 1 m step eased
    over a road's 15 m: a 27 % ramp. Airside strips meet over 100 m."""

    @staticmethod
    def _ground():
        rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
        x, z = cols * CELL, (N - 1 - rows) * CELL
        # A bowl along the taxiway: the ground under its far end is 6 m
        # lower than at the runway, under the runway it is level.
        return 100.0 - 6.0 * np.clip((z - 1000.0) / 300.0, 0.0, 1.0)

    def _taxiway_centre(self, transformer):
        runway = _runway_feature(transformer, [(x, 1000.0) for x in range(200, 1850, 25)],
                                 width="45")
        taxi = _runway_feature(transformer, [(1000.0, z) for z in range(1000, 1700, 25)],
                               aeroway="taxiway")
        taxi["properties"]["osm_id"] = 2
        feats, _ = aeroway_road_features(_fc(runway, taxi))
        network = build_network(_fc(*feats), None, "SE")
        after, stats = build_road_bed(self._ground(), network, transformer, CELL)
        assert stats is not None and stats["roads"] == 2 and stats["junctions_joined"] >= 1
        zs = np.arange(1025.0, 1650.0, 1.0)
        return sample_surface_local(after, np.full_like(zs, 1000.0), zs, SIZE)

    def test_no_ramp_where_the_taxiway_leaves_the_runway(self, transformer):
        centre = self._taxiway_centre(transformer)
        assert centre.max() - centre.min() > 1.0     # it does climb
        assert np.abs(np.diff(centre)).max() < 0.05  # but never steeper than 5 %

    def test_taxiways_meeting_beside_the_runway_take_its_height(self, transformer):
        """Hamar: two taxiways met 15 m off the runway's centre, on ground a
        metre above the runway's bed; their own junction set the height
        there and left a step at the runway's edge."""
        rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
        z = (N - 1 - rows) * CELL
        ground = 100.0 + 1.5 * np.exp(-((z - 1020.0) / 15.0) ** 2)  # a ridge
        runway = _runway_feature(transformer, [(x, 1000.0) for x in range(200, 1850, 25)],
                                 width="45")
        taxi_a = _runway_feature(transformer, [(1000.0, 1000.0), (1000.0, 1015.0),
                                               (1000.0, 1200.0)], aeroway="taxiway")
        taxi_b = _runway_feature(transformer, [(1000.0, 1015.0), (1100.0, 1015.0),
                                               (1100.0, 1200.0)], aeroway="taxiway")
        taxi_a["properties"]["osm_id"], taxi_b["properties"]["osm_id"] = 2, 3
        feats, _ = aeroway_road_features(_fc(runway, taxi_a, taxi_b))
        network = build_network(_fc(*feats), None, "SE")
        after, stats = build_road_bed(ground, network, transformer, CELL)
        assert stats["junctions_joined"] >= 2
        zs = np.arange(990.0, 1060.0, 1.0)
        line = sample_surface_local(after, np.full_like(zs, 1000.0), zs, SIZE)
        natural = sample_surface_local(ground, np.full_like(zs, 1000.0), zs, SIZE)
        assert natural.max() - natural.min() > 1.2          # the ridge is there
        assert np.abs(np.diff(line)).max() < 0.05

    @pytest.mark.parametrize("bump", [0.0, 1.5])
    def test_a_short_taxiway_ends_on_its_own_ground(self, transformer, bump):
        """Visby: a 69 m taxiway ran from the runway up onto a mound and
        ended there. The runway's hold and its 100 m ease ran past the
        taxiway's free end, which stayed a metre under the mound beside it:
        a 1 m step where the strip stops."""
        rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
        z = (N - 1 - rows) * CELL
        x = np.mgrid[0:N, 0:N][1].astype(np.float64) * CELL
        ground = 100.0 + 5.0 * np.clip((z - 1010.0) / 70.0, 0.0, 1.0)   # the mound
        # A knoll under the junction the runway smooths away and the taxiway
        # does not: the taxiway is moved by its height there.
        ground = ground + bump * np.exp(-((x - 1000.0) / 25.0) ** 2) * (z < 1030.0)
        runway = _runway_feature(transformer, [(x, 1000.0) for x in range(200, 1850, 25)],
                                 width="45")
        taxi = _runway_feature(transformer, [(1000.0, 1000.0), (1000.0, 1070.0)],
                               aeroway="taxiway")
        taxi["properties"]["osm_id"] = 2
        feats, _ = aeroway_road_features(_fc(runway, taxi))
        network = build_network(_fc(*feats), None, "SE")
        after, stats = build_road_bed(ground, network, transformer, CELL)
        assert stats["junctions_joined"] >= 1
        zs = np.arange(1020.0, 1071.0, 1.0)          # up the taxiway to its end
        line = sample_surface_local(after, np.full_like(zs, 1000.0), zs, SIZE)
        natural = sample_surface_local(ground, np.full_like(zs, 1000.0), zs, SIZE)
        assert line[-1] - line[0] > 2.0                   # it does climb
        grade = np.diff(line)
        assert np.abs(grade).max() < 0.2                  # steep up the mound,
        assert np.abs(np.diff(grade)).max() < 0.05        # but no step in it
        # and ends on its own ground (it ended a metre under it); past the
        # end the bed's cap meets the mound like a road's.
        assert abs(line[-1] - natural[-1]) < 0.1

    @pytest.mark.parametrize("low_kind", ["taxiway", "runway"])
    def test_a_short_taxiway_between_two_junctions_meets_both(self, transformer, low_kind):
        """Visby: 76 m taxiways ran between two taxiway junctions. Each
        junction's hold was eased over 100 m, through the other junction, so
        the strip stood 20-30 cm off the junction's height there: a seam
        where the beds meet."""
        rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
        z = (N - 1 - rows) * CELL
        ground = 100.0 + 3.0 * np.clip((z - 1000.0) / 76.0, 0.0, 1.0)
        # Visby's 77 m one left the runway: the runway's hold, applied last,
        # was eased through the taxiway junction at its other end.
        low = _runway_feature(transformer, [(x, 1000.0) for x in range(700, 1325, 25)],
                              aeroway=low_kind, width="45" if low_kind == "runway" else "")
        high = _runway_feature(transformer, [(x, 1076.0) for x in range(700, 1325, 25)],
                               aeroway="taxiway")
        link = _runway_feature(transformer, [(1000.0, 1000.0), (1000.0, 1076.0)],
                               aeroway="taxiway")
        for f, i in ((low, 1), (high, 2), (link, 3)):
            f["properties"]["osm_id"] = i
        feats, _ = aeroway_road_features(_fc(low, high, link))
        network = build_network(_fc(*feats), None, "SE")
        after, stats = build_road_bed(ground, network, transformer, CELL)
        assert stats["junctions_joined"] >= 2
        for zc in (1000.0, 1076.0):
            # Across the junction, along the cross strip: no seam.
            xs = np.arange(975.0, 1026.0, 1.0)
            line = sample_surface_local(after, xs, np.full_like(xs, zc + 4.0), SIZE)
            assert np.abs(np.diff(line)).max() < 0.05, zc
            # Up the link: no seam where it leaves either strip.
            zs = np.arange(zc - 15.0, zc + 16.0, 1.0)
            along = sample_surface_local(after, np.full_like(zs, 1000.0), zs, SIZE)
            assert np.abs(np.diff(along)).max() < 0.1, zc


def test_the_concrete_mask_is_imported():
    """#425: a written surface_concrete.png reaches the import manifest; it
    was in the ZIP and imported by nothing before it had an import slot."""
    from config.enfusion import SURFACE_MATERIAL_MAP, mask_import_order, surface_colour

    order = mask_import_order({"grass", "asphalt", "concrete"})
    assert "concrete" in order
    assert SURFACE_MATERIAL_MAP["concrete"].endswith("/Concrete_02.emat")
    assert surface_colour(SURFACE_MATERIAL_MAP["concrete"]) == (86, 83, 79)
