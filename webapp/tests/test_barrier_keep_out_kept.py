"""What no barrier stands on is worked out once per shape, and joined once.

Six layers ask ``_barrier_keep_out`` (the gardens, the industrial fences, the
sites, the barriers, the lamps, the delineators), and each time every
building was projected and grown again; three of them then joined the whole
list. A grown footprint is now kept by the outline it was made from, and the
join by the very objects joined. The shapes have to be the ones the old
computation gave, to the bit: it is kept here as the reference.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, shape

from config.barriers import BARRIER_KEEP_OFF_M
from services.coordinate_transformer import CoordinateTransformer
from services.enfusion_project_generator import EnfusionProjectGenerator

SIZE = (2048.0, 2048.0)
N = 1025
BBOX = {"west": 10.40, "south": 61.09, "east": 10.44, "north": 61.11}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


def _old_keep_out(self) -> list:
    """``_barrier_keep_out`` as it was (commit 9277ca2), word for word."""
    out = []
    for building in (self.building_data or {}).get("buildings") or []:
        if not building.get("enfusion_prefab") or not building.get("geometry"):
            continue
        try:
            local = self._local_polygon(shape(building["geometry"]))
        except Exception:  # noqa: BLE001
            local = None
        if local is not None and not local.is_empty:
            out.append(local.buffer(BARRIER_KEEP_OFF_M))
    for ring in self._building_boxes:
        out.append(Polygon(ring).buffer(BARRIER_KEEP_OFF_M))
    self._keep_clear_mapped_water()
    out.extend(g for g in self._water_ground if id(g) not in self._wetland_ids)
    if (self.rail_features or {}).get("features"):
        from services.railways import keep_clear_lines

        for line, reach in keep_clear_lines(self.rail_features, self.transformer):
            out.append(line.buffer(reach))
    if self.road_bridges:
        from services.road_bridges import _footprint

        out.extend(
            _footprint(p).buffer(BARRIER_KEEP_OFF_M)
            for p in self.road_bridges if p.height_a is not None
        )
    return out


def _lonlat(transformer, pts):
    return [list(transformer.local_to_wgs84(x, z)) for x, z in pts]


def _scene(transformer, seed: int = 0) -> EnfusionProjectGenerator:
    rng = np.random.default_rng(seed)
    buildings = []
    for k in range(120):
        x, z = rng.uniform(100, 1900, 2)
        w, d = rng.uniform(6, 20, 2)
        ring = _lonlat(transformer, [(x, z), (x + w, z), (x + w, z + d), (x, z + d), (x, z)])
        geometry = {"type": "Polygon", "coordinates": [ring]}
        if k % 15 == 0:      # a house in two parts, one with a yard in it
            x2 = x + w + 3
            hole = _lonlat(transformer, [(x2 + 2, z + 2), (x2 + 4, z + 2), (x2 + 4, z + 4), (x2 + 2, z + 4), (x2 + 2, z + 2)])
            ring2 = _lonlat(transformer, [(x2, z), (x2 + 8, z), (x2 + 8, z + 8), (x2, z + 8), (x2, z)])
            geometry = {"type": "MultiPolygon", "coordinates": [[ring], [ring2, hole]]}
        buildings.append({
            "geometry": geometry,
            # One in six has no prefab: nothing is placed, nothing to keep off.
            "enfusion_prefab": None if k % 6 == 5 else "Prefabs/House.et",
        })
    buildings.append({"enfusion_prefab": "Prefabs/House.et", "geometry": None})
    buildings.append({"enfusion_prefab": "Prefabs/House.et",
                      "geometry": {"type": "Polygon", "coordinates": [[[10.4, 61.1]]]}})   # no outline
    lake = _lonlat(transformer, [(300, 300), (420, 310), (430, 400), (310, 420), (300, 300)])
    bog = _lonlat(transformer, [(900, 900), (990, 900), (990, 990), (900, 990), (900, 900)])
    water = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [lake]},
         "properties": {"natural": "water", "water_type": "lake"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [bog]},
         "properties": {"natural": "wetland", "wetland": "bog", "water_type": "wetland"}},
    ]}
    rails = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "LineString",
                      "coordinates": _lonlat(transformer, [(100, 1500), (900, 1560), (1900, 1500)])},
         "properties": {"railway": "rail", "rail_kind": "line"}},
    ]}
    decks = [SimpleNamespace(joints=np.array([(600.0, 700.0), (640.0, 705.0)]), half_width_m=4.0, height_a=41.0),
             SimpleNamespace(joints=np.array([(1200.0, 300.0), (1230.0, 330.0)]), half_width_m=3.0, height_a=40.0)]
    grid = np.full((N, N), 40.0, dtype=np.float32)
    grid[0, 0] = 0.0
    gen = EnfusionProjectGenerator(
        map_name="T",
        metadata={"heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": 2.0},
                  "elevation": {"min_elevation_m": 0, "max_elevation_m": 100}},
        transformer=transformer, elevation_array=grid,
        building_data={"buildings": buildings}, water_features=water,
        rail_features=rails, road_bridges=decks,
    )
    gen._reset_tree_state()
    gen._building_boxes = [
        [(x, z), (x + 9.0, z + 1.0), (x + 8.0, z + 10.0), (x - 1.0, z + 9.0)]
        for x, z in rng.uniform(100, 1900, (80, 2)).tolist()
    ]
    return gen


def _wkb(shapes) -> list:
    return [g.wkb for g in shapes]


class TestKeepOut:
    def test_the_shapes_are_the_old_ones_every_time_it_is_asked(self, transformer):
        gen = _scene(transformer)
        want = _old_keep_out(gen)
        # The control: footprints, boxes, the lake (not the bog), the rail bed and both decks.
        assert len(want) == 100 + 80 + 1 + 1 + 2
        assert len(gen._water_ground) == 2 and len(gen._wetland_ids) == 1
        first = gen._barrier_keep_out()
        again = gen._barrier_keep_out()
        assert _wkb(first) == _wkb(want)
        assert _wkb(again) == _wkb(want)
        # Asked again, nothing is grown again: the same objects.
        assert [id(g) for g in first] == [id(g) for g in again]
        assert first is not again, "each caller adds to its own list"

    def test_a_building_more_a_box_more_and_a_building_less(self, transformer):
        """The buildings change between the layers (#567 holds some back and
        restores them): what is kept is by shape, not by when it was asked."""
        gen = _scene(transformer, 1)
        gen._barrier_keep_out()
        data = gen.building_data
        extra = {"enfusion_prefab": "Prefabs/Barn.et", "geometry": {
            "type": "Polygon",
            "coordinates": [_lonlat(transformer, [(50, 50), (70, 50), (70, 62), (50, 62), (50, 50)])]}}
        gen.building_data = {**data, "buildings": data["buildings"][7:] + [extra]}
        gen._building_boxes.append([(40.0, 40.0), (48.0, 40.0), (48.0, 46.0), (40.0, 46.0)])
        assert _wkb(gen._barrier_keep_out()) == _wkb(_old_keep_out(gen))
        # An outline edited in place is another outline.
        ring = extra["geometry"]["coordinates"][0]
        ring[1] = _lonlat(transformer, [(90, 50)])[0]
        assert _wkb(gen._barrier_keep_out()) == _wkb(_old_keep_out(gen))
        # A prefab taken away: the footprint is no longer kept off.
        gen.building_data["buildings"][0]["enfusion_prefab"] = None
        got = gen._barrier_keep_out()
        assert _wkb(got) == _wkb(_old_keep_out(gen))

    def test_an_outline_the_key_cannot_hold_is_worked_out_as_before(self, transformer):
        gen = _scene(transformer, 2)
        ring = np.array(_lonlat(transformer, [(50, 50), (70, 50), (70, 62), (50, 62), (50, 50)]))
        gen.building_data["buildings"].append(
            {"enfusion_prefab": "Prefabs/Barn.et", "geometry": {"type": "Polygon", "coordinates": [ring]}})
        gen._building_boxes.append(np.array([(40.0, 40.0), (48.0, 40.0), (48.0, 46.0), (40.0, 46.0)]))
        want = _old_keep_out(gen)
        assert _wkb(gen._barrier_keep_out()) == _wkb(want)
        assert _wkb(gen._barrier_keep_out()) == _wkb(want)

    def test_another_transformer_is_another_map(self, transformer):
        gen = _scene(transformer, 3)
        gen._barrier_keep_out()
        gen.transformer = CoordinateTransformer(
            bbox={"west": 10.41, "south": 61.09, "east": 10.45, "north": 61.11},
            crs="EPSG:25833", terrain_size_m=SIZE)
        gen._water_kept = False
        gen._reset_tree_state()
        assert _wkb(gen._barrier_keep_out()) == _wkb(_old_keep_out(gen))


def _old_local_footprint(self, geometry):
    """How the lamps and the delineators projected a building (9277ca2)."""
    try:
        return self._local_polygon(shape(geometry))
    except Exception:  # noqa: BLE001
        return None


class TestLocalFootprint:
    """The lamps and the delineators projected every building again; they
    take the footprint the keep-out projected."""

    def test_the_footprint_is_the_projected_outline(self, transformer):
        gen = _scene(transformer, 7)
        buildings = [b for b in gen.building_data["buildings"] if b.get("geometry")]
        kinds = set()
        for _ in range(2):
            for b in buildings:
                want = _old_local_footprint(gen, b["geometry"])
                got = gen._local_footprint(b["geometry"])
                assert (got is None) == (want is None)
                if want is not None:
                    assert got.wkb == want.wkb
                kinds.add(None if want is None else want.geom_type)
        # The control: single and split footprints, and one with no outline.
        assert {"Polygon", "MultiPolygon", None} <= kinds
        assert gen._local_footprint(buildings[0]["geometry"]) is gen._local_footprint(buildings[0]["geometry"])

    def test_the_lamps_and_the_delineators_get_what_they_got(self, transformer, monkeypatch):
        gen = _scene(transformer, 8)
        gen._barrier_keep_out()                    # the footprints are kept already
        lamps = gen._light_inputs()
        posts = gen._delineator_inputs()
        monkeypatch.setattr(type(gen), "_local_footprint", _old_local_footprint)
        monkeypatch.setattr(type(gen), "_barrier_keep_out", _old_keep_out)
        old_lamps = gen._light_inputs()
        old_posts = gen._delineator_inputs()
        # roads, buildings, land use, keep-out
        assert [(b.poly.wkb, b.building_type, b.lm_purpose, b.area_m2) for b in lamps[1]] == \
               [(b.poly.wkb, b.building_type, b.lm_purpose, b.area_m2) for b in old_lamps[1]]
        assert _wkb(lamps[3]) == _wkb(old_lamps[3])
        assert _wkb(posts[1]) == _wkb(old_posts[1])
        assert len(old_lamps[1]) == 100 and len(old_lamps[3]) > 280 and len(old_posts[1]) > 280

    def test_the_delineators_are_the_last_to_ask_and_nothing_is_kept_after(self, transformer):
        """The trees are planted after the delineators: what was kept for
        the six layers is let go, and worked out again if asked again."""
        gen = _scene(transformer, 9)
        want = _old_keep_out(gen)
        first = gen._barrier_keep_out()
        gen._barrier_keep_out_joined(first)
        gen._light_inputs()
        assert "_barrier_shapes_kept" in gen.__dict__ and "_barrier_keep_out_join" in gen.__dict__
        gen._delineator_inputs()
        assert "_barrier_shapes_kept" not in gen.__dict__ and "_barrier_keep_out_join" not in gen.__dict__
        again = gen._barrier_keep_out()
        assert _wkb(again) == _wkb(want) == _wkb(first)
        assert again[0] is not first[0], "grown again, not kept"
        # No roads written: the layer is not planned, and lets go all the same.
        assert gen._generate_delineators_layer() is None
        assert "_barrier_shapes_kept" not in gen.__dict__


class TestJoined:
    def test_the_same_list_is_joined_once_and_is_the_union(self, transformer, monkeypatch):
        gen = _scene(transformer, 4)
        calls = []
        real = shapely.union_all
        monkeypatch.setattr(shapely, "union_all", lambda g, **kw: (calls.append(len(g)), real(g, **kw))[1])
        a = gen._barrier_keep_out()
        b = gen._barrier_keep_out()
        joined = gen._barrier_keep_out_joined(a)
        assert gen._barrier_keep_out_joined(b) is joined
        assert calls == [len(a)]
        assert joined.wkb == real(_old_keep_out(gen)).wkb
        assert joined.geom_type == "MultiPolygon" and len(joined.geoms) > 100

    def test_another_list_is_joined_afresh(self, transformer):
        gen = _scene(transformer, 5)
        a = gen._barrier_keep_out()
        first = gen._barrier_keep_out_joined(a)
        fewer = a[:-3]
        assert gen._barrier_keep_out_joined(fewer).wkb == shapely.union_all(fewer).wkb
        swapped = a[::-1]
        assert gen._barrier_keep_out_joined(swapped).wkb == shapely.union_all(swapped).wkb
        # Equal shapes that are other objects are not taken for the same list.
        copies = [shapely.from_wkb(g.wkb) for g in a]
        assert gen._barrier_keep_out_joined(copies) is not first
        assert gen._barrier_keep_out_joined([]) is None

    def test_the_join_is_let_go_when_the_barriers_are_laid(self, transformer, monkeypatch):
        """The sites (props layer) and the barriers read one join; after the
        barriers layer nobody does, and it is not carried on."""
        gen = _scene(transformer, 10)
        gen.barrier_features = {"type": "FeatureCollection", "features": [
            {"type": "Feature",
             "properties": {"type": "fence", "barrier": "fence", "osm_id": 1, "fence_type": "", "wall": "",
                            "material": "", "height": "", "name": ""},
             "geometry": {"type": "LineString", "coordinates": _lonlat(transformer, [(50.0, 60.0), (95.0, 60.0)])}}]}
        calls = []
        real = shapely.union_all
        monkeypatch.setattr(shapely, "union_all", lambda g, **kw: (calls.append(len(g)), real(g, **kw))[1])
        keep_out = gen._barrier_keep_out()                 # as the sites ask
        gen._barrier_keep_out_joined(keep_out)
        layer = gen._generate_barriers_layer()
        assert layer and "osm way 1" in layer
        assert calls.count(len(keep_out)) == 1, "the barriers took the sites' join"
        assert "_barrier_keep_out_join" not in gen.__dict__
        assert "_barrier_shapes_kept" in gen.__dict__, "the lamps and the delineators still ask"

    def test_the_barrier_plans_take_the_join_they_are_given(self, transformer):
        """``plan_barriers`` and ``plan_carriageway_rails`` cut by the union
        they are handed, which is the one they would have made."""
        from services import barriers as br
        from services.forest_planter import TerrainHeights

        heights = TerrainHeights(np.full((N, N), 40.0), 2.0)
        rng = np.random.default_rng(6)
        ways = []
        for k in range(40):
            x, z = rng.uniform(100, 1800, 2)
            ways.append({"type": "Feature", "properties": {"type": "fence", "osm_id": k + 1},
                         "geometry": {"type": "LineString", "coordinates": _lonlat(
                             transformer, [(x, z), (x + rng.uniform(30, 120), z + rng.uniform(-40, 40))])}})
        features = {"type": "FeatureCollection", "features": ways}
        keep_out = [shapely.box(x, z, x + 30, z + 30) for x, z in rng.uniform(100, 1800, (200, 2))]

        def runs(plan):
            return [(r.osm_id, r.kind, r.points, [(p.piece.path, p.x, p.y, p.z, p.yaw) for p in r.pieces])
                    for r in plan["runs"]]

        old = br.plan_barriers(features, transformer, heights, SIZE, keep_out=keep_out, salt="T")
        new = br.plan_barriers(features, transformer, heights, SIZE, keep_out=keep_out, salt="T",
                               joined_keep_out=shapely.union_all(list(keep_out)))
        assert runs(new) == runs(old) and new["stats"] == old["stats"]
        free = br.plan_barriers(features, transformer, heights, SIZE, salt="T")
        assert len(runs(old)) > 40 and free["stats"]["length_m"] > old["stats"]["length_m"]

        a = br.CarriagewayRoad(LineString([(200.0, 1000.0), (1800.0, 1000.0)]), 4.0, "motorway", "yes", 1)
        b = br.CarriagewayRoad(LineString([(1800.0, 1016.0), (200.0, 1016.0)]), 4.0, "motorway", "yes", 2)
        blocks = [shapely.box(x, 985.0, x + 20.0, 1031.0) for x in (500.0, 900.0, 1300.0)]
        old = br.plan_carriageway_rails([a, b], heights, SIZE, keep_out=blocks, salt="T")
        new = br.plan_carriageway_rails([a, b], heights, SIZE, keep_out=blocks, salt="T",
                                        joined_keep_out=shapely.union_all(list(blocks)))
        assert runs(new) == runs(old) and new["stats"] == old["stats"]
        whole = br.plan_carriageway_rails([a, b], heights, SIZE, salt="T")
        assert len(runs(old)) > len(runs(whole)) >= 2, "the keep-out cuts the rails"
