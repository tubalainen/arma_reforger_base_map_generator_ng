"""Issue #574: terrace units that share a wall are merged into rows.

Lantmäteriet draws a radhus one unit at a time (Uppsala: 732 units, median
12.1 x 6.9 m, the 12 m side the party wall). The units below are drawn the
same way: UNIT_W along the row, UNIT_D deep, each sharing its long wall with
the next. Presence is asserted before anything about the rows: every test
first checks that the units became row houses (or, for a guard, that they
were there to merge).
"""

from __future__ import annotations

import math
import random

import pytest

import config.buildings as B
from services.terrace_rows import merge_terrace_units

LAT0, LON0 = 59.86, 17.64            # Uppsala
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))
UNIT_W, UNIT_D = 7.0, 12.0


def _ring(along, across, row_bearing, x0=0.0, y0=0.0):
    """A rectangle ``along`` m in compass direction ``row_bearing`` by
    ``across`` m, centred (x0, y0) m east and north of the origin."""
    t = math.radians(row_bearing)
    ux, uy = math.sin(t), math.cos(t)
    vx, vy = uy, -ux
    ring = []
    for sa, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = x0 + sa * along / 2 * ux + sv * across / 2 * vx
        n = y0 + sa * along / 2 * uy + sv * across / 2 * vy
        ring.append([LON0 + e * M_LON, LAT0 + n * M_LAT])
    return ring


def _feature(btype, ring, osm_id, source="lantmateriet"):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"osm_id": osm_id, "building_type": btype, "source": source,
                           "lm_purpose": "Bostad;Småhus radhus"}}


def _row(n, row_bearing=121.0, x0=0.0, y0=0.0, w=UNIT_W, d=UNIT_D, gap=0.0,
         btype="terrace", first_id=1):
    """``n`` units wall to wall along ``row_bearing``, centred on (x0, y0)."""
    t = math.radians(row_bearing)
    ux, uy = math.sin(t), math.cos(t)
    step = w + gap
    feats = []
    for k in range(n):
        s = (k - (n - 1) / 2.0) * step
        feats.append(_feature(btype, _ring(w, d, row_bearing, x0 + s * ux, y0 + s * uy),
                              f"u{first_id + k:03d}"))
    return feats


def _extract(*features, pack=None):
    from services.feature_extractor import extract_building_features
    fc = {"type": "FeatureCollection", "features": list(features)}
    return extract_building_features(fc, "SE", object_pack=pack)


def _xy(b):
    return ((b["center"][0] - LON0) / M_LON, (b["center"][1] - LAT0) / M_LAT)


def _transformer():
    from services.coordinate_transformer import CoordinateTransformer
    bbox = {"south": LAT0 - 0.004, "north": LAT0 + 0.004,
            "west": LON0 - 0.008, "east": LON0 + 0.008}
    tr = CoordinateTransformer(bbox=bbox, crs="EPSG:3006")
    tr.set_terrain_size((900.0, 900.0))
    return tr


# --- a straight row ------------------------------------------------------------------

def test_six_units_sharing_walls_become_one_row_of_three_houses():
    bearing = 121.0
    res = _extract(*_row(6, bearing))
    houses = res["buildings"]
    n = B.terrace_merged_row_units(6 * UNIT_W)
    assert n == 3
    assert len(houses) == n                                       # presence
    assert all(h["terrace_units_merged"] == 6 and h["row_count"] == n for h in houses)
    assert [h["row_index"] for h in houses] == list(range(n))
    assert all(h["osm_id"] == "u001" for h in houses)             # the smallest id
    assert {h["enfusion_prefab"] for h in houses} == set(B.TERRACE_ROW_PREFABS)
    # The row runs across the party walls, the houses' gables meet.
    for h in houses:
        assert h["footprint_bearing_deg"] == pytest.approx(bearing, abs=0.05)
        assert h["rotation_deg"] == pytest.approx(B.terrace_row_yaw(bearing), abs=0.05)
    pts = [_xy(h) for h in houses]
    for a, b in zip(pts, pts[1:]):
        assert math.dist(a, b) == pytest.approx(B.terrace_row_width_m(), abs=0.05)
        heading = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 180.0
        assert heading == pytest.approx(bearing, abs=0.1)
    mid = (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)
    assert math.dist(mid, (0.0, 0.0)) < 0.05                      # centred on the units
    stats = res["stats"]["terrace_rows"]
    assert stats["units"] == 6 and stats["rows"] == 1 and stats["units_merged"] == 6
    assert stats["row_houses"] == n and stats["rows_of_one_house"] == 0
    assert res["stats"]["total"] == n


@pytest.mark.parametrize("units, houses", [(2, 1), (3, 1), (4, 2), (5, 2), (7, 4), (9, 5)])
def test_a_run_holds_as_many_houses_as_fit_in_its_length(units, houses):
    placed = _extract(*_row(units))["buildings"]
    assert len(placed) == houses                                  # presence
    assert all(b.get("terrace_units_merged") == units for b in placed)
    # No house stands more than half the end slack past the units' ends.
    pts = [_xy(b) for b in placed]
    t = math.radians(121.0)
    reach = max(abs(x * math.sin(t) + y * math.cos(t)) for x, y in pts)
    assert reach + B.terrace_row_width_m() / 2 <= units * UNIT_W / 2 + B.TERRACE_ROW_END_SLACK_M / 2 + 1e-6


def test_a_short_row_runs_across_its_walls_not_along_its_box():
    """Two deep units: the pair's box is longer across the row than along it.
    The row is still laid across the party walls."""
    bearing = 40.0
    w, d = 6.3, 14.0                     # 12.6 m along the row, 14 m deep
    [house] = _extract(*_row(2, bearing, w=w, d=d))["buildings"]
    assert house["terrace_units_merged"] == 2                     # presence
    assert house["footprint_bearing_deg"] == pytest.approx(bearing, abs=0.05)
    assert house["rotation_deg"] == pytest.approx(B.terrace_row_yaw(bearing), abs=0.05)


def test_a_pair_shorter_than_one_house_stays_two_units():
    w = (B.terrace_row_width_m() - B.TERRACE_ROW_END_SLACK_M) / 2 - 0.2
    res = _extract(*_row(2, w=w))
    assert len(res["buildings"]) == 2                             # presence
    assert not any("terrace_units_merged" in b for b in res["buildings"])
    assert "terrace_rows" not in res["stats"]


def test_a_staggered_row_is_one_row():
    """Units set back from each other by turns (a kedjehus row) still share
    their walls; the row stays one."""
    bearing = 121.0
    t = math.radians(bearing)
    ux, uy, vx, vy = math.sin(t), math.cos(t), math.cos(t), -math.sin(t)
    feats = []
    for k in range(6):
        s, off = (k - 2.5) * UNIT_W, (1.5 if k % 2 else -1.5)
        feats.append(_feature("terrace", _ring(UNIT_W, UNIT_D, bearing,
                                               s * ux + off * vx, s * uy + off * vy), f"s{k}"))
    placed = _extract(*feats)["buildings"]
    assert len(placed) == 3                                       # presence
    assert all(b["terrace_units_merged"] == 6 for b in placed)
    assert all(b["footprint_bearing_deg"] == pytest.approx(bearing, abs=0.05) for b in placed)


# --- the guards ------------------------------------------------------------------------

def test_units_touching_at_a_corner_are_not_merged():
    a = _feature("terrace", _ring(UNIT_W, UNIT_D, 0.0, 0.0, 0.0), "a")
    b = _feature("terrace", _ring(UNIT_W, UNIT_D, 0.0, UNIT_D, UNIT_W), "b")
    res = _extract(a, b)
    assert len(res["buildings"]) == 2                             # presence
    assert not any("terrace_units_merged" in x for x in res["buildings"])
    assert "terrace_rows" not in res["stats"]


def test_units_sharing_a_short_stretch_of_wall_are_not_merged():
    """Two units offset so that only 2 m of wall is common, under
    TERRACE_WALL_MIN_M."""
    a = _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, 0.0, 0.0), "a")
    b = _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, UNIT_W, UNIT_D - 2.0), "b")
    assert B.TERRACE_WALL_MIN_M > 2.0
    res = _extract(a, b)
    assert len(res["buildings"]) == 2                             # presence
    assert "terrace_rows" not in res["stats"]


@pytest.mark.parametrize("other", ["house", "detached", "apartments", "semidetached_house"])
def test_a_terrace_unit_is_not_merged_with_another_type(other):
    feats = _row(4)
    feats[2]["properties"]["building_type"] = other
    res = _extract(*feats)
    merged = [b for b in res["buildings"] if "terrace_units_merged" in b]
    # u001+u002 are a run of two (one house); u004 is on its own.
    assert len(res["buildings"]) == 3                             # presence
    assert [b["terrace_units_merged"] for b in merged] == [2]
    assert res["stats"]["terrace_rows"]["units"] == 3
    assert any(b["building_type"] == other for b in res["buildings"])


@pytest.mark.parametrize("gap, merged", [(0.0, True), (0.2, True), (0.5, False), (1.0, False)])
def test_units_within_the_snap_share_a_wall(gap, merged):
    assert B.TERRACE_WALL_SNAP_M == pytest.approx(0.3)
    res = _extract(*_row(4, gap=gap))
    assert len(res["buildings"]) == (2 if merged else 4)          # presence
    assert ("terrace_rows" in res["stats"]) is merged


def test_a_row_bent_at_a_right_angle_becomes_two_rows():
    """An L: four units running east (x in [-3.5, 24.5], y in [-6, 6]), then
    four running north from the last one's back wall. The corner is a bend;
    each arm is its own row along its own direction."""
    feats = [_feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, k * UNIT_W, 0.0), f"e{k}")
             for k in range(4)]
    # North arm: x in [18.5, 30.5], so it meets only the last east unit.
    feats += [_feature("terrace", _ring(UNIT_W, UNIT_D, 0.0, 24.5,
                                        UNIT_D / 2 + UNIT_W / 2 + k * UNIT_W), f"n{k}")
              for k in range(4)]
    res = _extract(*feats)
    stats = res["stats"]["terrace_rows"]
    assert stats["units_merged"] == 8                             # presence
    assert stats["rows"] == 2 and stats["bends"] == 1
    rows = {}
    for b in res["buildings"]:
        rows.setdefault(round(b["footprint_bearing_deg"]) % 180, []).append(b)
    assert sorted(rows) == [0, 90]
    assert all(len(v) == 2 for v in rows.values())
    assert all(b["rotation_deg"] == pytest.approx(B.terrace_row_yaw(k), abs=0.05)
               for k, v in rows.items() for b in v)


def test_a_branch_is_cut_off_into_its_own_row():
    """A T: a straight row of five, and a second row of three meeting its
    middle unit's front wall. The straight row stays one row."""
    feats = _row(5, 90.0)                                # along the x axis, y in [-6, 6]
    for k in range(3):                                   # north from the middle unit
        y = UNIT_D / 2 + UNIT_W / 2 + k * UNIT_W
        feats.append(_feature("terrace", _ring(UNIT_W, UNIT_D, 0.0, 0.0, y), f"t{k}"))
    res = _extract(*feats)
    stats = res["stats"]["terrace_rows"]
    assert stats["units"] == 8                                    # presence
    assert stats["branches_cut"] == 1 and stats["rows"] == 2
    east = [b for b in res["buildings"] if round(b.get("footprint_bearing_deg", -1)) == 90]
    assert east and all(b["terrace_units_merged"] == 5 for b in east)


def test_terraces_drawn_as_whole_rows_are_not_merged_with_each_other():
    """Two OSM terraces drawn whole (52 x 10 m each), back to back along
    their long wall, stay two rows of four (#564); merging them would lay
    one row across both, 20 m long."""
    a = _feature("terrace", _ring(52.0, 10.0, 90.0, 0.0, 0.0), "w1", source="osm")
    b = _feature("terrace", _ring(52.0, 10.0, 90.0, 0.0, 10.0), "w2", source="osm")
    res = _extract(a, b)
    assert len(res["buildings"]) == 8                             # presence
    assert all(x["row_count"] == 4 for x in res["buildings"])
    assert not any("terrace_units_merged" in x for x in res["buildings"])
    assert all(round(x["footprint_bearing_deg"]) == 90 for x in res["buildings"])


def test_a_unit_next_to_a_whole_row_is_not_merged_into_it():
    row = _feature("terrace", _ring(52.0, UNIT_D, 90.0, 0.0, 0.0), "w1", source="osm")
    units = _row(3, 90.0, 26.0 + 1.5 * UNIT_W, 0.0, first_id=10)
    res = _extract(row, *units)
    whole = [x for x in res["buildings"] if x["osm_id"] == "w1"]
    merged = [x for x in res["buildings"] if "terrace_units_merged" in x]
    assert len(whole) == 4                                        # presence
    assert len(merged) == 1 and merged[0]["terrace_units_merged"] == 3
    assert res["stats"]["terrace_rows"]["whole_rows_left"] == 1


def test_units_with_a_notch_are_merged():
    """Lantmäteriet's units are seldom plain rectangles: each unit here has a
    2 x 3 m porch notch cut out of a front corner, which shortens one of its
    party walls to 9 m."""
    feats = []
    for k in range(6):
        x0 = (k - 2.5) * UNIT_W                       # row along x (bearing 90)
        ring = [[x0 - 3.5, -6.0], [x0 + 3.5, -6.0], [x0 + 3.5, 6.0], [x0 - 1.5, 6.0],
                [x0 - 1.5, 3.0], [x0 - 3.5, 3.0], [x0 - 3.5, -6.0]]
        ring = [[LON0 + e * M_LON, LAT0 + n * M_LAT] for e, n in ring]
        feats.append(_feature("terrace", ring, f"p{k}"))
    placed = _extract(*feats)["buildings"]
    assert len(placed) == 3                                       # presence
    assert all(b["terrace_units_merged"] == 6 for b in placed)
    assert all(b["footprint_bearing_deg"] == pytest.approx(90.0, abs=0.05) for b in placed)


def test_the_merge_does_not_change_the_features_it_was_given():
    feats = _row(4)
    fc_before = repr(feats)
    _extract(*feats)
    assert repr(feats) == fc_before


def test_the_rows_do_not_depend_on_the_order_of_the_units():
    feats = _row(7) + _row(5, 30.0, 0.0, 80.0, first_id=50)
    ref = _extract(*feats)["buildings"]
    assert len(ref) == 4 + 2                                      # presence
    shuffled = list(feats)
    random.Random(574).shuffle(shuffled)
    got = _extract(*shuffled)["buildings"]
    key = lambda b: (b["osm_id"], b["row_index"])
    assert [(b["osm_id"], b["row_index"], b["enfusion_prefab"]) for b in sorted(got, key=key)] \
        == [(b["osm_id"], b["row_index"], b["enfusion_prefab"]) for b in sorted(ref, key=key)]
    for a, b in zip(sorted(got, key=key), sorted(ref, key=key)):
        assert a["center"] == pytest.approx(b["center"], abs=1e-9)


def test_a_ring_of_units_is_opened_and_laid():
    """Four units in a 2 x 2 block each share walls with two others; the
    ring is opened at one wall, and the units are still laid as rows."""
    feats = [
        _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, 0.0, 0.0), "r0"),
        _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, UNIT_W, 0.0), "r1"),
        _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, UNIT_W, UNIT_D), "r2"),
        _feature("terrace", _ring(UNIT_W, UNIT_D, 90.0, 0.0, UNIT_D), "r3"),
    ]
    out, stats = merge_terrace_units([(f["properties"], f["geometry"]) for f in feats])
    assert stats is not None and stats["units"] == 4              # presence
    assert stats["rings_opened"] == 1
    assert stats["units_merged"] == 4 and stats["rows"] == 2
    assert len(out) == 2


def test_merge_leaves_everything_else_alone():
    other = _feature("apartments", _ring(30, 12, 10.0, 100.0, 100.0), "flat")
    lone = _feature("terrace", _ring(UNIT_W, UNIT_D, 10.0, -100.0, -100.0), "lone")
    items = [(f["properties"], f["geometry"]) for f in [other, lone, *_row(4)]]
    out, stats = merge_terrace_units(items)
    assert stats["rows"] == 1                                     # presence
    assert out[0] == items[0] and out[1] == items[1]
    assert len(out) == 3


def test_no_terrace_no_change():
    items = [(f["properties"], f["geometry"]) for f in _row(4, btype="house")]
    out, stats = merge_terrace_units(items)
    assert len(items) == 4 and out == items and stats is None


# --- the overlap pass -----------------------------------------------------------------

def test_every_house_of_merged_rows_survives_the_overlap_pass():
    from services.building_overlap import resolve_building_overlaps
    feats = []
    # Rows of 2..9 units at several bearings, 200 m apart; and two parallel
    # rows 30 m apart centre to centre (12 m deep units, gardens between).
    for i, n in enumerate(range(2, 10)):
        feats += _row(n, row_bearing=(17.0 * i) % 180, x0=-300 + 200 * (i % 4),
                      y0=-150 + 200 * (i // 4), first_id=100 * (i + 1))
    feats += _row(8, 90.0, 0.0, 300.0, first_id=1000) + _row(8, 90.0, 0.0, 330.0, first_id=2000)
    placed = _extract(*feats)["buildings"]
    expected = sum(B.terrace_merged_row_units(n * UNIT_W) for n in range(2, 10)) \
        + 2 * B.terrace_merged_row_units(8 * UNIT_W)
    assert len(placed) == expected                                # presence
    assert all("terrace_units_merged" in b for b in placed)
    stats = resolve_building_overlaps(placed, _transformer())
    assert stats["considered"] == expected
    assert stats["dropped"] == 0


def test_units_kept_apart_lose_half_to_the_overlap_pass_and_merged_ones_none():
    """What #574 fixes: the same units, merged and not."""
    from services.building_overlap import resolve_building_overlaps
    import services.terrace_rows as tr
    feats = _row(8)
    merged = _extract(*feats)["buildings"]
    orig = tr.merge_terrace_units
    tr.merge_terrace_units = lambda o: (list(o), None)
    try:
        apart = _extract(*feats)["buildings"]
    finally:
        tr.merge_terrace_units = orig
    assert len(apart) == 8 and len(merged) == 4                   # presence
    assert resolve_building_overlaps(apart, _transformer())["dropped"] >= 3
    assert resolve_building_overlaps(merged, _transformer())["dropped"] == 0


# --- counts ----------------------------------------------------------------------------

def test_the_counts_reach_the_features_summary():
    from services.feature_extractor import extract_all_features
    fc = {"type": "FeatureCollection", "features": _row(6)}
    buildings = _extract(*_row(6))
    summary = extract_all_features({"buildings": fc}, "SE", buildings=buildings)["summary"]
    assert summary["buildings"] == 3                              # presence
    assert summary["terrace_rows"]["rows"] == 1
    assert summary["terrace_rows"]["units_merged"] == 6
    lone = _extract(_feature("terrace", _ring(UNIT_W, UNIT_D, 0.0), "x"))
    summary = extract_all_features({"buildings": {}}, "SE", buildings=lone)["summary"]
    assert summary["buildings"] == 1 and "terrace_rows" not in summary


def test_the_guide_says_how_many_units_were_merged():
    from services.setup_guide_generator import SetupGuideGenerator
    gen = SetupGuideGenerator.__new__(SetupGuideGenerator)
    gen.features = {"terrace_rows": {"units": 732, "units_merged": 683, "rows": 164,
                                     "row_houses": 345}}
    note = gen._terrace_rows_note()
    assert "683 of 732 terrace units" in note and "164 rows of 345 row houses" in note
    gen.features = {}
    assert gen._terrace_rows_note() == ""


def test_merged_rows_on_a_pack_map_are_the_base_game_row():
    placed = _extract(*_row(6), pack="sfp_objects")["buildings"]
    assert len(placed) == 3                                       # presence
    assert all(b["enfusion_prefab"] in B.TERRACE_ROW_PREFABS for b in placed)
