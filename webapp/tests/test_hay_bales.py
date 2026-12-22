"""#481 B: hay bales in rows on one in three cut stubble fields.

Owner, 2026-12-14: round or square per field, off the field's edges, the
roads with their ditches and everything built; deterministic per field.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from shapely.geometry import LineString, Polygon, box

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.hay_bales import (  # noqa: E402
    BALE_EDGE_INSET_M,
    BALE_FIELD_SHARE,
    BALE_MAX_PER_FIELD,
    BALE_PREFABS,
    BALE_ROAD_CLEAR_M,
)
from services.hay_bales import (  # noqa: E402
    ROUND,
    SQUARE,
    bale_entities,
    bale_kind,
    footprint,
    has_bales,
    plan_bales,
    plan_field,
)

FIELD = box(0, 0, 400, 200)          # a 400 x 200 m field, long side east-west


def _keyed(want_bales: bool, kind: str | None = None, start: int = 0) -> str:
    for i in range(start, start + 5000):
        k = f"osm_id:{i}"
        if has_bales(k) == want_bales and (kind is None or bale_kind(k) == kind):
            return k
    raise AssertionError("no key found")


def test_both_kinds_are_measured_base_game_prefabs():
    assert set(BALE_PREFABS) == {ROUND, SQUARE}
    for p in BALE_PREFABS.values():
        assert p.path.startswith("Prefabs/Props/Agriculture/Farm/HayBale_01")
        assert len(p.guid) == 16 and p.size_x > 0.5 and p.size_z > 0.5 and p.height > 0.5


def test_three_in_four_cut_fields_and_square_bales_only():
    """E2E 2026-12-14: bales on most cut fields, the square bale only."""
    keys = [f"osm_id:{i}" for i in range(6000)]
    share = sum(map(has_bales, keys)) / len(keys)
    assert BALE_FIELD_SHARE == 0.75
    assert abs(share - BALE_FIELD_SHARE) < 0.03
    assert {bale_kind(k) for k in keys} == {SQUARE}


@pytest.mark.parametrize("kind", [ROUND, SQUARE])
def test_rows_inside_the_field_off_its_edge(kind):
    key = _keyed(True)
    spots = plan_field(key, FIELD, prefab=kind)
    # Presence first.
    assert len(spots) >= 10
    assert {s.prefab for s in spots} == {kind}
    inner = FIELD.buffer(-BALE_EDGE_INSET_M + 0.01)
    for s in spots:
        assert inner.contains(footprint(s))
    assert len(spots) <= BALE_MAX_PER_FIELD


def test_rows_follow_the_fields_long_side():
    key = _keyed(True, SQUARE)
    spots = plan_field(key, FIELD)
    p = BALE_PREFABS[SQUARE]
    # The long side runs east (bearing 90); yaw = bearing + yaw_to_row, +-jitter.
    for s in spots:
        d = ((s.yaw - (90.0 + p.yaw_to_row)) + 90.0) % 180.0 - 90.0
        assert abs(d) <= 12.5
    # Several rows: the bales spread across the field's short side.
    zs = sorted(s.z for s in spots)
    assert zs[-1] - zs[0] > 60


def test_the_same_field_gets_the_same_bales():
    key = _keyed(True)
    assert plan_field(key, FIELD) == plan_field(key, FIELD)


def test_no_bale_on_a_road_and_its_ditch_through_the_field():
    key = _keyed(True)
    road = LineString([(-10, 100), (410, 100)])
    half = 3.0
    keep_out = [road.buffer(half + BALE_ROAD_CLEAR_M)]
    control = plan_bales([(key, FIELD)])
    assert any(abs(s.z - 100) < half + BALE_ROAD_CLEAR_M for s in control), \
        "the control must have bales where the road will be"
    spots = plan_bales([(key, FIELD)], keep_out)
    assert spots
    for s in spots:
        assert road.distance(footprint(s)) >= half + BALE_ROAD_CLEAR_M - 0.01


def test_no_bale_on_a_building_inside_the_field():
    key = _keyed(True)
    barn = box(180, 80, 220, 120).buffer(4.0)
    spots = plan_bales([(key, FIELD)], [barn])
    assert spots and not any(footprint(s).intersects(barn) for s in spots)


def test_fields_without_the_draw_get_none_and_stats_add_up():
    yes, no = _keyed(True), _keyed(False)
    stats: dict = {}
    spots = plan_bales([(yes, FIELD), (no, box(1000, 0, 1400, 200))], None, stats)
    assert spots and all(s.field == yes for s in spots)
    assert stats["cut_fields"] == 2 and stats["fields_with_bales"] == 1
    assert stats["bales"] == len(spots)


def test_a_small_field_gets_none():
    key = _keyed(True)
    assert plan_field(key, box(0, 0, 30, 30)) == []
    assert plan_field(key, box(0, 0, 60, 60))      # a small paddock does


def test_entities_carry_the_measured_prefab_and_height_rule():
    key = _keyed(True)
    spots = plan_field(key, FIELD)

    class Flat:
        def at(self, xs, zs):
            import numpy as np
            return np.full(len(xs), 42.0)

    ents = bale_entities(spots, Flat())
    assert len(ents) == len(spots)
    for e in ents:
        p = BALE_PREFABS[e["spot"].prefab]
        assert (e["path"], e["guid"], e["cls"]) == (p.path, p.guid, p.cls)
        assert math.isclose(e["coords"][1], 0.0 if p.relative_y else 42.0 + p.origin_above_bottom)
        assert math.isclose(e["coords"][0], e["spot"].x)


def test_props_layer_writes_bales_for_a_cut_field(tmp_path):
    """End to end through the project generator: a cut field with bales puts
    them in props.layer, clear of a road across it."""
    from services.crop_stage import stage
    from services.enfusion_project_generator import EnfusionProjectGenerator

    # A farmland polygon whose id is cut and has bales.
    for i in range(20000):
        f = {"type": "Feature", "properties": {"type": "farmland", "osm_id": i}}
        if stage(f) == "cut" and has_bales(f"osm_id:{i}"):
            break
    gen = EnfusionProjectGenerator.__new__(EnfusionProjectGenerator)
    gen.plant_hay_bales = True
    gen.transformer = object()
    gen._clear_ground = []
    gen._building_boxes = []
    # A 4 m road across the field's middle, as the roads layer wrote it.
    gen._road_lines_written = [({"width_m": 4.0}, [(80.0, 200.0), (520.0, 200.0)])]
    gen.field_features = None
    gen.terrain_width, gen.terrain_depth = 450.0, 1000.0   # the field runs 50 m off the map
    poly = box(100, 100, 500, 300)
    gen.land_use_features = {"features": [{**f, "geometry": poly.__geo_interface__}]}
    gen._local_polygon = lambda g: g
    class Flat:
        def at(self, xs, zs):
            import numpy as np
            return np.full(len(xs), 7.0)

    gen._built_ground = lambda: (Flat(),)
    gen._render_prefab_instance = lambda **kw: f"{kw['cls']} : \"{{{kw['guid']}}}{kw['path']}\" {kw['coords']}\n"
    lines = gen._hay_bale_lines()
    assert lines and all("HayBale_01" in ln for ln in lines)
    assert sum(gen.bale_counts.values()) == len(lines) == gen.bale_stats["bales"]
    assert len(gen._clear_ground) == len(lines)       # later layers keep off them
    # Off the road, its bed, its ditch and the grass strip, both sides of it.
    road = LineString([(80.0, 200.0), (520.0, 200.0)])
    sides = {"n": 0, "s": 0}
    for ln in lines:
        x, _, z = eval(ln.split(" ", 3)[-1])
        assert road.distance(Polygon([(x - 2, z - 2), (x + 2, z - 2), (x + 2, z + 2), (x - 2, z + 2)])) \
            >= 2.0 + BALE_ROAD_CLEAR_M - 2.5
        sides["n" if z > 200 else "s"] += 1
    assert sides["n"] and sides["s"]
    # None off the map's east edge, nor within the field's inset of it.
    assert max(eval(ln.split(" ", 3)[-1])[0] for ln in lines) <= 450.0 - BALE_EDGE_INSET_M + 2.0
    gen.plant_hay_bales = False
    assert gen._hay_bale_lines() == []


def test_an_absolute_y_bale_sits_on_the_heightmap_at_its_spot():
    """Absolute Y (#306's trap the other way round): Y is the terrain height,
    sampled where the bale lies, plus the origin's height above the box's
    bottom; on a slope the lowest ground under the box, so no corner floats."""
    import numpy as np

    class Slope:          # height = 50 + 0.1 * x + 0.05 * z
        def at(self, xs, zs):
            return 50.0 + 0.1 * np.asarray(xs) + 0.05 * np.asarray(zs)

    key = _keyed(True)
    spots = plan_field(key, FIELD)
    assert spots
    for e in bale_entities(spots, Slope()):
        s, p = e["spot"], BALE_PREFABS[e["spot"].prefab]
        assert not p.relative_y
        x, y, z = e["coords"]
        here = 50.0 + 0.1 * x + 0.05 * z
        corners = footprint(s).exterior.coords
        lowest = min(50.0 + 0.1 * cx + 0.05 * cz for cx, cz in corners)
        assert math.isclose(y, min(lowest, here) + p.origin_above_bottom, abs_tol=1e-6)
        # Within the box's half-diagonal drop of the ground at the bale's own spot.
        assert here - 0.4 <= y - p.origin_above_bottom <= here


def test_only_what_reaches_into_a_field_is_joined_and_the_bales_are_the_same(monkeypatch):
    """A long road's box covers fields the road never touches. Joining its
    outline into each of them was most of the props layer on a large map;
    leaving it out gives the same bales (the field's own outline comes back
    from a different overlay, so a position may differ in its last bits)."""
    import numpy as np
    from shapely.strtree import STRtree

    from services import hay_bales

    rng = np.random.default_rng(3)
    fields, k = [], 0
    while len(fields) < 25:
        cx, cz = rng.uniform(200, 1800, 2)
        key = f"way/{k}"
        k += 1
        if hay_bales.has_bales(key):
            fields.append((key, box(cx, cz, cx + rng.uniform(80, 160), cz + rng.uniform(80, 160))))
    keep = []
    for _ in range(40):                     # diagonals: a box far larger than the road
        a, b = rng.uniform(0, 2000, 2), rng.uniform(0, 2000, 2)
        keep.append(LineString([a, (a + b) / 2 + rng.normal(0, 30, 2), b]).buffer(6.0))
    keep += [box(x, z, x + 12, z + 9).buffer(3.0) for x, z in rng.uniform(0, 2000, (300, 2))]

    asked = {"boxes": 0, "reaching": 0}
    real = STRtree.query

    def counting(self, geom, predicate=None, **kw):
        asked["boxes"] += len(real(self, geom))
        hit = real(self, geom, predicate=predicate, **kw)
        asked["reaching"] += len(hit)
        return hit

    monkeypatch.setattr(STRtree, "query", counting)
    new_stats: dict = {}
    new = plan_bales(fields, keep, new_stats)
    assert asked["reaching"] < 0.7 * asked["boxes"], "populated control: boxes that do not reach"

    monkeypatch.setattr(STRtree, "query", lambda self, geom, predicate=None, **kw: real(self, geom))
    old_stats: dict = {}
    old = plan_bales(fields, keep, old_stats)
    assert len(new) > 50 and new_stats == old_stats
    assert [(s.prefab, s.field, s.yaw) for s in new] == [(s.prefab, s.field, s.yaw) for s in old]
    for a, b in zip(new, old):
        assert abs(a.x - b.x) < 1e-9 and abs(a.z - b.z) < 1e-9
        assert f"{a.x:.4f} {a.z:.4f}" == f"{b.x:.4f} {b.z:.4f}"
    # And some field does lose ground to what reaches into it.
    free = plan_bales(fields, None, {})
    assert len(free) > len(new)
