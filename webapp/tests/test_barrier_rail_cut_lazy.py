"""The guard rails' own road cut is joined when a guard rail asks for it.

``plan_barriers`` joined every road of the map twice: once grown by the
barriers' clearance, once by the guard rails' (a rail stands at the road's
edge, so its cut is narrower). Only a guard rail is cut by the second, and a
map with none mapped paid for it all the same. The old function is kept here
as the reference.
"""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, box

from config.barriers import (
    BARRIER_OPENING_HALF_M, BARRIER_ROAD_CLEARANCE_M, BARRIER_TERRAIN_INSET_M, GUARD_RAIL_EDGE_M,
    family_for,
)
from services import barriers as br
from tests.test_barriers import FAM, SIZE, _fc, _feature, _gate, _ground


def _old_plan_barriers(features, transformer, heights, bounds, roads=(), keep_out=(),
                       salt: str = "", extra=()) -> dict:
    """``plan_barriers`` as it was (commit 9277ca2), word for word, on the
    module's own helpers."""
    stats = br._empty_stats()
    runs: list = []
    feats = (features or {}).get("features") or []
    width, depth = bounds
    terrain = box(BARRIER_TERRAIN_INSET_M, BARRIER_TERRAIN_INSET_M,
                  width - BARRIER_TERRAIN_INSET_M, depth - BARRIER_TERRAIN_INSET_M)

    openings = []
    for f in feats:
        g = f.get("geometry") or {}
        if (f.get("properties") or {}).get("type") == "opening" and g.get("type") == "Point":
            pts = br._local_line([g.get("coordinates") or []], transformer)
            if pts:
                openings.append(Point(pts[0]).buffer(BARRIER_OPENING_HALF_M))
    stats["openings"] = len(openings)
    opening_area = shapely.union_all(openings) if openings else None
    road_lines = [(line, float(half)) for line, half in roads if line is not None and not line.is_empty]
    road_area = shapely.union_all(
        [line.buffer(half + BARRIER_ROAD_CLEARANCE_M) for line, half in road_lines]
    ) if road_lines else None
    rail_road_area = shapely.union_all(
        [line.buffer(half + GUARD_RAIL_EDGE_M - 0.1) for line, half in road_lines]
    ) if road_lines else None
    blocked = shapely.union_all(list(keep_out)) if keep_out else None
    road_tree = shapely.STRtree([line for line, _ in road_lines]) if road_lines else None
    for area in (road_area, rail_road_area, opening_area, blocked):
        if area is not None:
            shapely.prepare(area)

    def ways():
        for f in feats:
            props = f.get("properties") or {}
            g = f.get("geometry") or {}
            kind = props.get("type")
            if kind == "opening" or g.get("type") != "LineString":
                continue
            stats["ways"] += 1
            family = br.family_for(props)
            if family is None:
                stats["no_family"] += 1
                continue
            coords = br._local_line(g.get("coordinates") or [], transformer)
            if len(coords) < 2:
                continue
            yield LineString(coords), kind, family, props.get("osm_id")
        for line, kind, family, key in extra:
            if line is not None and not line.is_empty and family is not None:
                yield line, kind, family, key

    for line, kind, family, osm_id in ways():
        pushed = 0.0
        if kind == "guard_rail" and road_tree is not None:
            near = [road_lines[i] for i in road_tree.query(line.buffer(30.0))]
            line, pushed = br._push_off_roads(line, near, stats)
            stats["max_push_m"] = max(stats["max_push_m"], round(pushed, 2))
        geom = line.intersection(terrain)
        if geom.is_empty:
            stats["outside"] += 1
            continue
        cut = rail_road_area if kind == "guard_rail" else road_area
        if cut is not None and cut.intersects(geom):
            stats["cut_by_roads"] += 1
            geom = geom.difference(cut)
        if opening_area is not None and opening_area.intersects(geom):
            stats["cut_by_openings"] += 1
            geom = geom.difference(opening_area)
        if blocked is not None and blocked.intersects(geom):
            geom = geom.difference(blocked)
        parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        if geom.geom_type == "MultiLineString":
            geom = shapely.line_merge(geom)
            parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        br._lay_parts(parts, kind, family, osm_id, heights, road_lines, road_tree,
                      salt, stats, runs, pushed)
    stats["length_m"] = round(stats["length_m"], 1)
    return {"runs": runs, "stats": stats}


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer
    from tests.test_barriers import BBOX

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


@pytest.fixture(scope="module")
def rolling():
    return _ground(lambda x, z: 40.0 + 0.03 * x + 2.0 * np.sin(z / 55.0))


def _scene(transformer, seed: int, rails: bool):
    rng = np.random.default_rng(seed)
    size = SIZE[0]
    roads = []
    for _ in range(10):
        x0, x1 = rng.uniform(100, size - 100, 2)
        roads.append((LineString([(x0, 0.0), ((x0 + x1) / 2 + rng.uniform(-60, 60), size / 2), (x1, size)]), 3.5))
    ways, gates = [], []
    for k in range(80):
        x, z = rng.uniform(60, size - 160, 2)
        pts = [(x, z)]
        for _ in range(int(rng.integers(1, 5))):
            pts.append((pts[-1][0] + rng.uniform(-40, 60), pts[-1][1] + rng.uniform(-40, 60)))
        ways.append(_feature(transformer, pts, osm_id=k + 1))
        if k % 5 == 0:
            gates.append(_gate(transformer, (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2,
                               osm_id=500 + k))
    if rails:
        # Guard rails beside the roads (pushed to the edge), across them, and far off.
        for k, (road, half) in enumerate(roads):
            for s0 in (200.0, 700.0, 1300.0):
                a, b = road.interpolate(s0), road.interpolate(s0 + 150.0)
                off = rng.uniform(-1.0, 6.0)
                ways.insert(int(rng.integers(0, len(ways))), _feature(
                    transformer, [(a.x + off, a.y), (b.x + off, b.y)], kind="guard_rail",
                    osm_id=2000 + 10 * k + int(s0 // 100)))
        ways.append(_feature(transformer, [(100.0, 900.0), (1900.0, 930.0)], kind="guard_rail", osm_id=3000))
    keep_out = [box(x, z, x + 14, z + 10) for x, z in rng.uniform(40, size - 60, (150, 2))]
    extra = [(LineString([(x, z), (x + 30, z), (x + 30, z + 25), (x, z + 25), (x, z)]), "fence", FAM, f"plot{k}")
             for k, (x, z) in enumerate(rng.uniform(100, size - 100, (40, 2)).tolist())]
    return _fc(*ways, *gates), roads, keep_out, extra


def _runs(plan):
    return [(r.osm_id, r.kind, r.family.key, r.points, r.pushed_m,
             [(p.piece.path, repr(p.x), repr(p.y), repr(p.z), repr(p.yaw), repr(p.pitch)) for p in r.pieces])
            for r in plan["runs"]]


class TestTheGuardRailCut:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_the_same_runs_as_with_both_areas_joined_up_front(self, transformer, rolling, seed):
        features, roads, keep_out, extra = _scene(transformer, seed, rails=True)
        want = _old_plan_barriers(features, transformer, rolling, SIZE, roads=roads, keep_out=keep_out,
                                  salt="T", extra=extra)
        got = br.plan_barriers(features, transformer, rolling, SIZE, roads=roads, keep_out=keep_out,
                               salt="T", extra=extra)
        assert _runs(got) == _runs(want) and got["stats"] == want["stats"]
        # The control: rails pushed and cut, fences cut, all of it laid.
        stats = want["stats"]
        assert stats["guard_rails_pushed"] >= 5 and stats["cut_by_roads"] >= 20
        assert stats["cut_by_openings"] >= 5 and stats["by_kind"]["guard_rail"]["runs"] >= 10
        assert stats["by_kind"]["fence"]["runs"] >= 80
        # The rails' cut is its own: cut by the fences' wider one they come out otherwise.
        assert GUARD_RAIL_EDGE_M - 0.1 != BARRIER_ROAD_CLEARANCE_M

    def test_no_guard_rail_no_second_join(self, transformer, rolling, monkeypatch):
        features, roads, keep_out, extra = _scene(transformer, 4, rails=False)
        want = _old_plan_barriers(features, transformer, rolling, SIZE, roads=roads, keep_out=keep_out,
                                  salt="T", extra=extra)
        joins = []
        real = shapely.union_all
        monkeypatch.setattr(shapely, "union_all", lambda g, **kw: (joins.append(len(g)), real(g, **kw))[1])
        got = br.plan_barriers(features, transformer, rolling, SIZE, roads=roads, keep_out=keep_out,
                               salt="T", extra=extra)
        assert _runs(got) == _runs(want) and got["stats"] == want["stats"]
        assert joins.count(len(roads)) == 1, "the roads are joined once, for the fences"
        assert want["stats"]["cut_by_roads"] >= 20
        # With one guard rail the second join is made, once.
        joins.clear()
        one = _fc(*features["features"], _feature(transformer, [(100.0, 900.0), (1900.0, 930.0)],
                                                  kind="guard_rail", osm_id=3000),
                  _feature(transformer, [(100.0, 1200.0), (1900.0, 1230.0)], kind="guard_rail", osm_id=3001))
        br.plan_barriers(one, transformer, rolling, SIZE, roads=roads, keep_out=keep_out, salt="T")
        assert joins.count(len(roads)) == 2

    def test_no_roads_at_all(self, transformer, rolling):
        features, _, keep_out, extra = _scene(transformer, 5, rails=True)
        want = _old_plan_barriers(features, transformer, rolling, SIZE, keep_out=keep_out, salt="T", extra=extra)
        got = br.plan_barriers(features, transformer, rolling, SIZE, keep_out=keep_out, salt="T", extra=extra)
        assert _runs(got) == _runs(want) and got["stats"] == want["stats"]
        assert want["stats"]["by_kind"]["guard_rail"]["runs"] >= 10
