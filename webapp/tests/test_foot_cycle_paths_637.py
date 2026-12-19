"""Foot and cycle paths, and tractor roads (#637, with #635's tractor width).

The owner's E2E of v1.49.0 (SE_59N_15E): a cycle path beside road T 566 was
built as a 1.75 m two-rut gravel trail, a paved one at the 3.5 m asphalt
floor. The owner's decisions, 2026-12-19, are the class table these tests
pin (config.roads, "Foot and cycle paths, tractor roads").

Every guard first shows what it guards against on the same fixture: a ditch
that is cut without the path, a pine floor that is there without the strip,
a lamp row that stands when the road is further away.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import LineString, Point

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import config.street_lights as lights_cfg  # noqa: E402
from config.roads import (  # noqa: E402
    PREFAB_SURFACE,
    ROAD_BED_MARGIN_M,
    ROAD_BUILT_WIDTH_PROP,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_PROP,
    ROAD_FOOT_CYCLE_CLASSES,
    ROAD_FOOT_CYCLE_WIDTH_M,
    ROAD_KIND_FOOT_CYCLE,
    ROAD_KIND_PROP,
    ROAD_KIND_TRACTOR,
    ROAD_KIND_WIDTH_RANGE_M,
    ROAD_MERGE_KEY_PROPS,
    ROAD_NATURAL_PATH_WIDTH_M,
    ROAD_PATH_LIT_PROP,
    ROAD_PATH_STRIP_MIN_RUN_M,
    ROAD_SURFACE_PROP,
    ROAD_WIDTH_OVERRIDE_MIN_M,
    road_built_width_m,
    road_width_for,
    road_width_override_m,
)
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.path_strips import StripLine, find_path_strips  # noqa: E402
from services.road_bed import build_road_bed  # noqa: E402
from services.road_processor import (  # noqa: E402
    build_network,
    classify_road_features,
    feature_built_width_m,
    process_roads,
    select_road_prefab,
)
from services.road_topology import stitch_ways  # noqa: E402
from services.street_lights import LightRoad, plan_street_lights  # noqa: E402
from services.surface_mask_generator import (  # noqa: E402
    generate_surface_masks,
    has_road_verge,
    path_strip_zone,
)
from services.utils.terrain_surface import sample_surface_local  # noqa: E402

SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _way(transformer, osm_id, points, highway, **tags):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            list(transformer.local_to_wgs84(x, z)) for x, z in points]},
        "properties": {"osm_id": osm_id, "highway": highway, **tags},
    }


def _square(transformer, x0, z0, x1, z1, kind):
    ring = [list(transformer.local_to_wgs84(x, z))
            for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0))]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"type": kind}}


# ---------------------------------------------------------------------------
# The class table
# ---------------------------------------------------------------------------

# (highway, tags) -> (prefab, built width, painted surface)
TABLE = [
    # Paved: the narrow asphalt road, 3.0 m cycleway, 2.5 m footway and path.
    ("cycleway", {"surface": "asphalt"}, "RG_Road_Asphalt_E_01_Narrow", 3.0, "asphalt"),
    ("footway", {"surface": "paving_stones"}, "RG_Road_Asphalt_E_01_Narrow", 2.5, "asphalt"),
    ("path", {"surface": "concrete"}, "RG_Road_Asphalt_E_01_Narrow", 2.5, "asphalt"),
    # Unpaved: the dirt trail (no ruts) at the same widths.
    ("cycleway", {"surface": "unpaved"}, "RG_TrailDirt_01", 3.0, "dirt"),
    ("cycleway", {"surface": "compacted"}, "RG_TrailDirt_01", 3.0, "dirt"),
    ("cycleway", {"surface": "fine_gravel"}, "RG_TrailDirt_01", 3.0, "dirt"),
    ("footway", {"surface": "ground"}, "RG_TrailDirt_01", 2.5, "dirt"),
    ("path", {"surface": "ground"}, "RG_TrailDirt_01", 2.5, "dirt"),
    ("path", {"surface": "compacted"}, "RG_TrailDirt_01", 2.5, "dirt"),
    # A literal surface=gravel keeps the gravel trail at its own width.
    ("cycleway", {"surface": "gravel"}, "RG_TrailGravel_01", 1.75, "gravel"),
    ("path", {"surface": "gravel"}, "RG_TrailGravel_01", 1.75, "gravel"),
    # No surface tag, outside a town: the stone-dust strip; an untagged
    # `path` there is a natural path and stays a trail at 1.75 m.
    ("cycleway", {}, "RG_TrailDirt_01", 3.0, "dirt"),
    ("footway", {}, "RG_TrailDirt_01", 2.5, "dirt"),
    ("path", {}, "RG_TrailDirt_01", ROAD_NATURAL_PATH_WIDTH_M, "dirt"),
    # The widths are the class's: a width or lanes tag is not read.
    ("cycleway", {"surface": "asphalt", "width": "2"}, "RG_Road_Asphalt_E_01_Narrow", 3.0, "asphalt"),
    ("cycleway", {"surface": "asphalt", "width": "5"}, "RG_Road_Asphalt_E_01_Narrow", 3.0, "asphalt"),
    ("footway", {"surface": "compacted", "width": "1"}, "RG_TrailDirt_01", 2.5, "dirt"),
]


def _one(transformer, highway, tags, land_use=None, buildings=None):
    way = _way(transformer, 1, [(600, 100), (600, 500), (600, 900)], highway, **tags)
    return classify_road_features(_fc(way), land_use, "SE", buildings=buildings)["features"][0]


class TestTheClassTable:
    @pytest.mark.parametrize("highway, tags, prefab, width, surface", TABLE)
    def test_prefab_width_and_paint(self, transformer, highway, tags, prefab, width, surface):
        f = _one(transformer, highway, tags)
        p = f["properties"]
        assert p[ROAD_KIND_PROP] == ROAD_KIND_FOOT_CYCLE
        assert p[ROAD_SURFACE_PROP] == surface
        assert feature_built_width_m(f) == width == p[ROAD_BUILT_WIDTH_PROP]
        road = process_roads(_fc(f), "SE")["roads"][0]
        assert road["enfusion_prefab"] == prefab
        assert road["built_width_m"] == width and road["width_m"] == width
        # #266: the prefab paints the surface the masks paint under it.
        assert PREFAB_SURFACE[prefab] == surface
        assert p[ROAD_DITCH_PROP] is False

    def test_every_class_of_the_table_is_covered(self):
        assert {row[0] for row in TABLE} == set(ROAD_FOOT_CYCLE_CLASSES)
        assert ROAD_FOOT_CYCLE_WIDTH_M == {"cycleway": 3.0, "footway": 2.5, "path": 2.5}

    def test_the_asphalt_floor_is_lowered_for_these_classes_only(self, transformer):
        assert ROAD_WIDTH_OVERRIDE_MIN_M == 3.5
        # Presence: a paved cycleway is built under the floor...
        assert feature_built_width_m(_one(transformer, "cycleway", {"surface": "asphalt"})) == 3.0
        # ...and a service way tagged just as narrow is not.
        service = _one(transformer, "service", {"surface": "asphalt", "width": "2"})
        assert service["properties"][ROAD_KIND_PROP] == ""
        assert feature_built_width_m(service) == 3.5
        assert road_width_for("RG_Road_Asphalt_E_01_Narrow", 2.5) == 3.5
        assert road_width_for("RG_Road_Asphalt_E_01_Narrow", 2.5, ROAD_KIND_FOOT_CYCLE) == 2.5

    def test_only_measured_widths_are_built(self):
        # The probe of 2026-12-19: each prefab's range, never outside it.
        ranges = ROAD_KIND_WIDTH_RANGE_M[ROAD_KIND_FOOT_CYCLE]
        assert ranges == {"RG_Road_Asphalt_E_01_Narrow": (2.5, 3.0), "RG_TrailDirt_01": (1.75, 3.0)}
        assert road_width_for("RG_TrailDirt_01", 9.0, ROAD_KIND_FOOT_CYCLE) == 3.0
        assert road_width_for("RG_TrailDirt_01", 0.5, ROAD_KIND_FOOT_CYCLE) == 1.75
        # The gravel trail stretches its stones when widened: never widened.
        assert road_width_for("RG_TrailGravel_01", 3.0, ROAD_KIND_FOOT_CYCLE) == 1.75
        # Without the kind every prefab builds what it built before #637.
        assert road_width_for("RG_TrailDirt_01", 3.0) == 1.75
        assert road_width_for("RG_Road_Forest_01", 3.0) == 4.5

    def test_a_trail_built_wider_than_its_prefab_carries_the_line(self):
        # Before #637 the line was written only below the prefab's width.
        assert road_built_width_m("RG_TrailDirt_01") == 1.75
        assert road_width_override_m("RG_TrailDirt_01", 2.5) == 2.5
        assert road_width_override_m("RG_TrailDirt_01", 1.75) is None
        assert road_width_override_m("RG_Road_Forest_01", 3.0) == 3.0
        assert road_width_override_m("RG_Road_Forest_01", 4.5) is None

    def test_a_natural_path_stays_a_trail(self, transformer):
        """Owner, 2026-12-19, from the pictures: an untagged `path` outside
        a town is 1.75 m. A footway, a cycleway, a surface-tagged path and a
        path in a town are not."""
        assert ROAD_NATURAL_PATH_WIDTH_M == 1.75
        assert feature_built_width_m(_one(transformer, "path", {})) == 1.75
        assert feature_built_width_m(_one(transformer, "path", {"surface": "ground"})) == 2.5
        assert feature_built_width_m(_one(transformer, "footway", {})) == 2.5
        assert feature_built_width_m(_one(transformer, "cycleway", {})) == 3.0
        town = _fc(_square(transformer, 400, 300, 800, 700, "residential"))
        assert feature_built_width_m(_one(transformer, "path", {}, land_use=town)) == 2.5

    def test_a_bridleway_stays_the_dirt_trail(self, transformer):
        f = _one(transformer, "bridleway", {})
        assert f["properties"][ROAD_KIND_PROP] == ""
        assert feature_built_width_m(f) == 1.75


class TestInsideATown:
    """No surface tag: asphalt inside a town, the stone-dust strip outside.
    A town: urban land use at the way's middle, or a building within 50 m."""

    @pytest.mark.parametrize("highway", ROAD_FOOT_CYCLE_CLASSES)
    def test_urban_land_use_paves_an_untagged_path(self, transformer, highway):
        town = _fc(_square(transformer, 400, 300, 800, 700, "residential"))
        # Guard first: the same way with no town is the strip.
        assert _one(transformer, highway, {})["properties"][ROAD_SURFACE_PROP] == "dirt"
        f = _one(transformer, highway, {}, land_use=town)
        assert f["properties"][ROAD_SURFACE_PROP] == "asphalt"
        assert feature_built_width_m(f) == ROAD_FOOT_CYCLE_WIDTH_M[highway]
        assert select_road_prefab(highway, "asphalt", 2.5, ROAD_KIND_FOOT_CYCLE) == (
            "RG_Road_Asphalt_E_01_Narrow")

    def test_a_building_within_50_m_is_a_town_too(self, transformer):
        near = _fc(_square(transformer, 640, 490, 650, 510, "house"))      # 40 m east
        far = _fc(_square(transformer, 660, 490, 670, 510, "house"))       # 60 m east
        assert _one(transformer, "cycleway", {}, buildings=far)["properties"][
            ROAD_SURFACE_PROP] == "dirt"
        assert _one(transformer, "cycleway", {}, buildings=near)["properties"][
            ROAD_SURFACE_PROP] == "asphalt"

    def test_a_surface_tag_wins_over_the_town(self, transformer):
        town = _fc(_square(transformer, 400, 300, 800, 700, "residential"))
        f = _one(transformer, "cycleway", {"surface": "unpaved"}, land_use=town)
        assert f["properties"][ROAD_SURFACE_PROP] == "dirt"

    def test_forest_land_use_is_no_town(self, transformer):
        forest = _fc(_square(transformer, 400, 300, 800, 700, "forest"))
        assert _one(transformer, "path", {}, land_use=forest)["properties"][
            ROAD_SURFACE_PROP] == "dirt"


class TestTractorRoads:
    def test_a_rough_track_is_the_forest_road_at_3_m(self, transformer):
        f = _one(transformer, "track", {"tracktype": "grade5"})
        assert f["properties"][ROAD_KIND_PROP] == ROAD_KIND_TRACTOR
        road = process_roads(_fc(f), "SE")["roads"][0]
        assert (road["enfusion_prefab"], road["built_width_m"], road["surface"]) == (
            "RG_Road_Forest_01", 3.0, "gravel")
        assert road["road_kind"] == ROAD_KIND_TRACTOR

    def test_a_tractor_road_has_no_ditch(self, transformer):
        """Owner, 2026-12-19: none from either source. Guard first: the
        same way one grade better is cut a ditch on this terrain."""
        def cells(tags):
            way = _way(transformer, 1, [(500, z) for z in range(100, 925, 8)], "track", **tags)
            roads = classify_road_features(_fc(way), None, "SE")
            terrain = np.full((513, 513), 60.0, dtype=np.float32)
            bedded, stats = build_road_bed(terrain, roads, transformer, 2.0)
            return roads["features"][0]["properties"], stats["ditch_cells"], float(bedded.min())

        props, n, low = cells({"tracktype": "grade3"})
        assert props[ROAD_DITCH_PROP] is True and n > 1000 and low < 59.5
        for tags in ({"tracktype": "grade5"}, {"tracktype": "grade4", "surface": "dirt"}):
            props, n, low = cells(tags)
            assert props[ROAD_KIND_PROP] == ROAD_KIND_TRACTOR
            assert props[ROAD_DITCH_PROP] is False
            assert n == 0 and low > 59.9, tags

    def test_which_tracks_are_roads_is_unchanged(self, transformer):
        # #465: every other track is the 4.5 m road with a verge and a ditch.
        for tags in ({}, {"tracktype": "grade2"}, {"tracktype": "grade3"}):
            f = _one(transformer, "track", tags)
            assert f["properties"][ROAD_KIND_PROP] == ""
            assert feature_built_width_m(f) == 4.5
            assert has_road_verge(f) and f["properties"][ROAD_DITCH_PROP] is True

    def test_no_verge_at_any_width(self, transformer):
        # Guard first: a 4.5 m track has the verge; the kinds do not,
        # although all are built over the 2 m the rule used to read.
        assert has_road_verge(_one(transformer, "track", {}))
        for highway, tags in (("track", {"tracktype": "grade4"}), ("cycleway", {}),
                              ("footway", {"surface": "asphalt"}),
                              ("path", {"surface": "compacted"})):
            f = _one(transformer, highway, tags)
            assert feature_built_width_m(f) >= 2.0
            assert not has_road_verge(f), highway


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

class TestTheLayer:
    @pytest.fixture(scope="class")
    def layer(self, transformer):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        ways = _fc(
            _way(transformer, 1, [(100, 150), (400, 150), (700, 150)], "cycleway", surface="asphalt"),
            _way(transformer, 2, [(100, 300), (400, 300), (700, 300)], "cycleway", surface="unpaved"),
            _way(transformer, 3, [(100, 450), (400, 450), (700, 450)], "footway", surface="asphalt"),
            _way(transformer, 4, [(100, 600), (400, 600), (700, 600)], "path"),
            _way(transformer, 5, [(100, 750), (400, 750), (700, 750)], "cycleway", surface="gravel"),
            _way(transformer, 6, [(100, 900), (400, 900), (700, 900)], "track", tracktype="grade5"),
        )
        roads = process_roads(build_network(ways, None, "SE"), "SE")["roads"]
        metadata = {
            "heightmap": {"dimensions": "513x513", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": dict(BBOX)},
        }
        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=metadata, road_data={"roads": roads},
            transformer=transformer, elevation_array=None,
        )
        gen._reset_naming_state()
        return gen, gen._generate_roads_layer()

    def test_generator_roadwidth_and_built_width_agree(self, layer):
        gen, text = layer
        found = {}
        for m in re.finditer(r"^SplineShapeEntity (\S+) \{(.*?)^\}", text, re.M | re.S):
            block = m.group(2)
            prefab = re.search(r'/(RG_\w+)\.et"', block).group(1)
            line = re.search(r"^   RoadWidth (\S+)$", block, re.M)
            built = re.search(r"\n     Width (\S+)\n", block)
            found[m.group(1)] = (prefab, line and float(line.group(1)), built and float(built.group(1)))
        by_id = {s["osm_id"]: found[s["entity"]] for s in gen.road_splines}
        assert by_id == {
            1: ("RG_Road_Asphalt_E_01_Narrow", 3.0, 3.0),
            2: ("RG_TrailDirt_01", 3.0, 3.0),
            3: ("RG_Road_Asphalt_E_01_Narrow", 2.5, 2.5),
            # A natural path at the trail's own width: no line.
            4: ("RG_TrailDirt_01", None, 1.75),
            # The gravel trail at its own width: no line.
            5: ("RG_TrailGravel_01", None, 1.75),
            6: ("RG_Road_Forest_01", 3.0, 3.0),
        }


# ---------------------------------------------------------------------------
# The strip between a road and a path beside it
# ---------------------------------------------------------------------------

def _straight(x, z0, z1, step=4.0):
    zs = np.arange(z0, z1 + 0.1, step)
    return np.full_like(zs, x), zs


class TestTheStripGeometry:
    def _road(self):
        return StripLine(*_straight(500.0, 100.0, 900.0), width=6.0, ditch=True)

    def test_a_path_along_the_road_makes_one_strip_on_its_side(self):
        path = StripLine(*_straight(510.0, 300.0, 700.0), width=3.0, path=True)
        strips = find_path_strips([self._road(), path])
        assert len(strips) == 1
        s = strips[0]
        assert 380.0 <= s.length_m <= 404.0 and s.ditch
        # Between the two: in the strip. Beyond the path, on the other side
        # of the road, before and after the stretch: not.
        assert s.strip.contains(Point(505.0, 500.0))
        assert not s.strip.contains(Point(513.0, 500.0))
        assert not s.strip.contains(Point(495.0, 500.0))
        assert not s.strip.contains(Point(505.0, 250.0))
        # No ditch out to the ditch's own reach on that side only (the road
        # is 6 m: 3 + 2 of bed + 8 of ditch = 13 m).
        assert s.ditch_free.contains(Point(512.5, 500.0))
        assert not s.ditch_free.contains(Point(487.5, 500.0))
        # The fade runs on along the road, on the same side.
        assert s.fade.contains(Point(505.0, 292.0)) and not s.ditch_free.contains(Point(505.0, 292.0))
        assert not s.fade.contains(Point(495.0, 292.0))

    def test_the_other_side(self):
        path = StripLine(*_straight(490.0, 300.0, 700.0), width=3.0, path=True)
        (s,) = find_path_strips([self._road(), path])
        assert s.strip.contains(Point(495.0, 500.0)) and not s.strip.contains(Point(505.0, 500.0))

    def test_a_path_crossing_the_road_is_no_strip(self):
        zs = np.full(101, 500.0)
        crossing = StripLine(np.linspace(300.0, 700.0, 101), zs, width=3.0, path=True)
        assert find_path_strips([self._road(), crossing]) == []

    def test_a_path_too_far_away_is_no_strip(self):
        # 3 + 2 + 8 + 1.5 + 2 = 16.5 m is the reach; 20 m is beyond it.
        near = StripLine(*_straight(516.0, 300.0, 700.0), width=3.0, path=True)
        far = StripLine(*_straight(520.0, 300.0, 700.0), width=3.0, path=True)
        assert len(find_path_strips([self._road(), near])) == 1
        assert find_path_strips([self._road(), far]) == []

    def test_a_short_touch_is_no_strip(self):
        short = StripLine(*_straight(510.0, 500.0, 500.0 + ROAD_PATH_STRIP_MIN_RUN_M - 6.0, step=1.0),
                          width=3.0, path=True)
        assert find_path_strips([self._road(), short]) == []

    def test_two_roads_or_two_paths_make_none(self):
        other = StripLine(*_straight(510.0, 300.0, 700.0), width=6.0, ditch=True)
        assert find_path_strips([self._road(), other]) == []
        a = StripLine(*_straight(500.0, 100.0, 900.0), width=3.0, path=True)
        b = StripLine(*_straight(506.0, 100.0, 900.0), width=3.0, path=True)
        assert find_path_strips([a, b]) == []


CELL = 2.0
N = 513
X = 500.0
PATH_X = X + 14.0
# From the road's centre line to the middle of its ditch bottom (a 6 m road).
BOTTOM = 3.0 + ROAD_BED_MARGIN_M + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M / 2.0


class TestNoDitchBetweenRoadAndPath:
    @pytest.fixture(autouse=True)
    def _plain_ditches(self, monkeypatch):
        import services.road_bed as road_bed

        monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", 0.0)

    def _roads(self, transformer, with_path=True, path_highway="cycleway"):
        road = _way(transformer, 1, [(X, z) for z in range(100, 925, 8)], "unclassified",
                    surface="asphalt", width="6")
        ways = [road]
        if with_path:
            ways.append(_way(transformer, 2, [(PATH_X, z) for z in range(300, 705, 8)],
                             path_highway, surface="asphalt"))
        return classify_road_features(_fc(*ways), None, "SE")

    def _bed(self, transformer, **kw):
        terrain = np.full((N, N), 60.0, dtype=np.float32)
        return build_road_bed(terrain, self._roads(transformer, **kw), transformer, CELL)

    @staticmethod
    def _below(terrain, offset, z_from, z_to):
        """How far the ground ``offset`` metres east of the road lies below
        the road's centre line, every 2 m along it."""
        zs = np.arange(z_from, z_to, 2.0)
        centre = sample_surface_local(terrain, np.full_like(zs, X), zs, SIZE)
        beside = sample_surface_local(terrain, np.full_like(zs, X + offset), zs, SIZE)
        return centre - beside

    def test_the_ditch_is_cut_on_both_sides_without_a_path(self, transformer):
        """Presence: the fixture's road has a ditch either side."""
        bedded, stats = self._bed(transformer, with_path=False)
        assert self._below(bedded, +BOTTOM, 350, 650).min() > 0.8
        assert self._below(bedded, -BOTTOM, 350, 650).min() > 0.8
        assert stats["path_strips"] == 0

    def test_no_ditch_on_the_paths_side_along_the_stretch(self, transformer):
        bedded, stats = self._bed(transformer)
        assert stats["path_strips"] == 1 and 380 <= stats["path_strip_m"] <= 410
        # Flat from the road to the path: nowhere between them below the road.
        for offset in np.arange(2.0, PATH_X - X, 1.0):
            assert self._below(bedded, offset, 320, 680).max() < 0.05, offset
        # The other side keeps its ditch, at full depth.
        assert self._below(bedded, -BOTTOM, 320, 680).min() > 0.8
        # And so does the path's side away from the stretch: it fades out
        # before the path, it is not gone along the whole road.
        assert self._below(bedded, +BOTTOM, 120, 260).min() > 0.8
        assert self._below(bedded, +BOTTOM, 740, 880).min() > 0.8

    def test_the_ditch_fades_out_before_the_path(self, transformer):
        bedded, _ = self._bed(transformer)
        depth = self._below(bedded, +BOTTOM, 270, 300)
        # Shallower towards the path's start (z 300), no wall across it.
        assert depth[0] > depth[-1] and depth[-1] < 0.5
        assert np.abs(np.diff(depth)).max() < 0.5

    def test_another_way_beside_the_road_leaves_the_ditch(self, transformer):
        """The rule is for foot and cycle paths: any other way beside the
        road keeps the road's ditch (its own bed fills what it lies on)."""
        _, stats = self._bed(transformer, path_highway="service")
        assert stats["path_strips"] == 0


# --- the paint ---------------------------------------------------------------

BOUNDS = (15.0, 58.0, 15.006, 58.004)
W, H = 512, 448
ROAD_ROW = 200
PATH_ROW = 188                    # 12 m north of the road, at 1 m cells
PATH_COLS = (120, 380)
# Rows between the two that the road's own verge does not reach.
STRIP_ROWS = slice(PATH_ROW + 3, ROAD_ROW - 8)


def _lng(col):
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _px_line(points, props):
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "LineString", "coordinates": [[_lng(c), _lat(r)] for c, r in points]}}


def _paint_roads(with_path):
    # A service way has no ditch and a narrow verge (its bed and 2 m), so
    # the ground 5-8 m from it is forest floor unless the strip takes it.
    roads = [_px_line([(0, ROAD_ROW), (W, ROAD_ROW)],
                      {"highway": "service", "surface": "asphalt", "osm_id": 1})]
    if with_path:
        roads.append(_px_line([(PATH_COLS[0], PATH_ROW), (PATH_COLS[1], PATH_ROW)],
                              {"highway": "cycleway", "surface": "asphalt", "osm_id": 2}))
    return roads


def _paint(out, with_path):
    ring = [[_lng(0), _lat(0)], [_lng(W), _lat(0)], [_lng(W), _lat(H)],
            [_lng(0), _lat(H)], [_lng(0), _lat(0)]]
    forest = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
              "properties": {"type": "forest", "leaf_type": "needleleaved"}}
    osm = {"roads": _fc(*_paint_roads(with_path)), "forests": _fc(forest),
           "land_use": _fc(), "water": _fc(), "buildings": _fc()}
    result = generate_surface_masks(
        elevation=np.full((H, W), 100.0, dtype=np.float32), osm_data=osm, bounds=BOUNDS,
        cell_size_m=1.0, output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
    )
    loaded = {}
    for s in ("grass", "pine_floor", "asphalt"):
        p = out / f"surface_{s}.png"
        loaded[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                     else np.zeros((H, W), dtype=np.int32))
    return loaded, result


class TestTheStripIsGrass:
    @pytest.fixture(scope="class")
    def maps(self, tmp_path_factory):
        return (_paint(tmp_path_factory.mktemp("strip"), True),
                _paint(tmp_path_factory.mktemp("control"), False))

    def test_the_zone_lies_between_the_two(self):
        roads = classify_road_features(_fc(*_paint_roads(True)), None, "SE")
        zone, stats = path_strip_zone(roads, BOUNDS, W, H, 1.0)
        assert stats["strips"] == 1 and 236 <= stats["length_m"] <= 264
        c0, c1 = PATH_COLS[0] + 10, PATH_COLS[1] - 10
        assert zone[PATH_ROW + 2:ROAD_ROW - 1, c0:c1].all()
        assert not zone[ROAD_ROW + 2:ROAD_ROW + 14, :].any()        # the road's other side
        assert not zone[:PATH_ROW - 2, :].any()                     # beyond the path
        assert not zone[:, :PATH_COLS[0] - 4].any() and not zone[:, PATH_COLS[1] + 4:].any()

    def test_without_the_path_the_forest_floor_is_there(self, maps):
        """Presence: the control has pine floor where the strip goes."""
        _, (control, _) = maps
        c0, c1 = PATH_COLS[0] + 10, PATH_COLS[1] - 10
        assert control["pine_floor"][STRIP_ROWS, c0:c1].min() > 200

    def test_the_strip_is_grass(self, maps):
        (with_path, result), _ = maps
        c0, c1 = PATH_COLS[0] + 10, PATH_COLS[1] - 10
        rows = STRIP_ROWS
        assert with_path["pine_floor"][rows, c0:c1].max() == 0
        assert with_path["grass"][rows, c0:c1].min() > 200
        # Beyond the path and on the road's other side the forest floor stays.
        assert with_path["pine_floor"][PATH_ROW - 12:PATH_ROW - 6, c0:c1].min() > 200
        assert with_path["pine_floor"][ROAD_ROW + 8:ROAD_ROW + 14, c0:c1].min() > 200
        assert result["road_verge"]["path_strips"]["strips"] == 1

    def test_the_paint_under_each_is_its_own(self, maps):
        (with_path, _), _ = maps
        c0, c1 = PATH_COLS[0] + 10, PATH_COLS[1] - 10
        assert with_path["asphalt"][PATH_ROW, c0:c1].min() == 255
        assert with_path["asphalt"][ROAD_ROW, c0:c1].min() == 255


# ---------------------------------------------------------------------------
# Lamps
# ---------------------------------------------------------------------------

LIGHT_BOUNDS = (2048.0, 2048.0)


def _light(z, x0=500.0, x1=900.0, highway="residential", half=3.0, lit="", osm_id=1):
    return LightRoad(LineString([(x0, z), (x1, z)]), half, highway, lit, "", osm_id)


def _lamps(roads, buildings=(), stats=None):
    return plan_street_lights(roads, list(buildings), (), (), LIGHT_BOUNDS, stats)


class TestLamps:
    @pytest.mark.parametrize("highway", sorted(ROAD_FOOT_CYCLE_CLASSES))
    def test_a_lit_path_gets_the_village_lamp(self, highway):
        lamps = _lamps([_light(1000.0, highway=highway, half=1.5, lit="yes")])
        assert len(lamps) >= 10
        assert all(lamp.prefab is lights_cfg.LAMP_VILLAGE for lamp in lamps)
        assert lights_cfg.LAMP_VILLAGE.key == "LampStreet_E_01_4m"
        # Just outside the path's edge.
        assert all(abs(abs(lamp.z - 1000.0) - (1.5 + lights_cfg.LAMP_EDGE_OFFSET_M)) < 0.01
                   for lamp in lamps)

    @pytest.mark.parametrize("highway", sorted(ROAD_FOOT_CYCLE_CLASSES))
    def test_only_the_tag_lights_a_path(self, highway):
        from shapely.geometry import box

        from services.street_lights import LightBuilding

        houses = [LightBuilding(box(x - 5, 1015, x + 5, 1025), "detached", "", 100.0)
                  for x in range(540, 880, 30)]
        # Guard first: the same houses light a street.
        assert _lamps([_light(1000.0)], houses)
        assert _lamps([_light(1000.0, highway=highway, half=1.5)], houses) == []
        assert highway not in lights_cfg.LIT_CLASSES

    def test_a_path_beside_a_lit_road_shares_the_roads_lamps(self):
        road = _light(1000.0, highway="tertiary", lit="yes", osm_id=1)
        beside = _light(1010.0, highway="cycleway", half=1.5, lit="yes", osm_id=2)
        away = _light(1040.0, highway="cycleway", half=1.5, lit="yes", osm_id=3)
        # Guard first: far enough from the road the path has its own row.
        own = [lamp for lamp in _lamps([road, away]) if lamp.osm_id == 3]
        assert len(own) >= 10
        from services.street_lights import _empty_stats

        stats = _empty_stats()
        lamps = _lamps([road, beside], stats=stats)
        assert [lamp for lamp in lamps if lamp.osm_id == 2] == []
        assert [lamp for lamp in lamps if lamp.osm_id == 1]
        assert stats["paths_sharing_road_lamps"] == 1 and stats["shared_m"] == 400.0

    def test_a_path_beside_a_dark_road_keeps_its_lamps(self):
        road = _light(1000.0, highway="tertiary", osm_id=1)
        beside = _light(1012.0, highway="cycleway", half=1.5, lit="yes", osm_id=2)
        assert len([lamp for lamp in _lamps([road, beside]) if lamp.osm_id == 2]) >= 10

    def test_the_part_that_leaves_the_road_is_lit(self):
        road = _light(1000.0, x0=500.0, x1=700.0, highway="tertiary", lit="yes", osm_id=1)
        path = _light(1010.0, x0=500.0, x1=1100.0, highway="footway", half=1.25, lit="yes", osm_id=2)
        own = [lamp for lamp in _lamps([road, path]) if lamp.osm_id == 2]
        assert own and min(lamp.x for lamp in own) > 700.0
        assert max(lamp.x for lamp in own) > 1050.0

    def test_a_lit_path_is_not_stitched_into_a_dark_one(self, transformer):
        assert ROAD_PATH_LIT_PROP in ROAD_MERGE_KEY_PROPS and ROAD_KIND_PROP in ROAD_MERGE_KEY_PROPS

        def classified(*ways):
            return classify_road_features(_fc(*ways), None, "SE")["features"]

        a = _way(transformer, 1, [(100, 500), (300, 500)], "cycleway", surface="asphalt", lit="yes")
        b = _way(transformer, 2, [(300, 500), (500, 500)], "cycleway", surface="asphalt")
        b["geometry"]["coordinates"][0] = list(a["geometry"]["coordinates"][-1])
        twin = {**b, "properties": {**b["properties"], "lit": "yes"}}
        # Guard first: two lit ones are one road.
        assert len(stitch_ways(classified(a, twin))) == 1
        assert len(stitch_ways(classified(a, b))) == 2
        # A street's `lit` tag never split it, and still does not.
        s1 = _way(transformer, 3, [(100, 700), (300, 700)], "residential", lit="yes")
        s2 = _way(transformer, 4, [(300, 700), (500, 700)], "residential")
        s2["geometry"]["coordinates"][0] = list(s1["geometry"]["coordinates"][-1])
        assert len(stitch_ways(classified(s1, s2))) == 1


# ---------------------------------------------------------------------------
# Bridges and stream crossings keep their rules at the new widths
# ---------------------------------------------------------------------------

class TestCrossingsKeepTheirRules:
    def test_paths_ford_and_cycleways_get_the_narrow_pipe(self):
        from config.bridges import BRIDGE_NO_DECK_CLASSES, BRIDGE_WIDE_MIN_BUILT_M
        from config.roads import STREAM_CULVERT_NARROW_HIGHWAYS
        from services.stream_crossings import FORD_HIGHWAYS

        assert {"path", "footway"} <= set(FORD_HIGHWAYS) and "cycleway" not in FORD_HIGHWAYS
        assert "cycleway" in STREAM_CULVERT_NARROW_HIGHWAYS
        # #601: no deck for a path or footway bridge; a cycleway keeps the
        # narrow deck, which every one of these widths is under.
        assert {"path", "footway"} <= BRIDGE_NO_DECK_CLASSES
        assert "cycleway" not in BRIDGE_NO_DECK_CLASSES
        assert max(ROAD_FOOT_CYCLE_WIDTH_M.values()) < BRIDGE_WIDE_MIN_BUILT_M
