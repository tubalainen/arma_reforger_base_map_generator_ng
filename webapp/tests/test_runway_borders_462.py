"""Issue #462: the runway edge as Everon and Arland draw it: the worn grey
band round the paved airfield (RG_RunwayBorder_01), the white edge line down
each runway's sides (RG_Runway_Line80_01) and the skid marks.

Presence first: the airfield must yield lines before their geometry is judged.
The rules are config.runway_furniture's, read off the base game's own spline
decals by a census (2026-12-14): the band centred on the concrete edge, along
the sides and across the ends, broken at a taxiway mouth; the white line 1 m
inside the edge, the whole length, runways only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import runway_furniture as cfg  # noqa: E402
from services.runway_borders import plan_runway_borders  # noqa: E402

BOUNDS = (2000.0, 2000.0)
RUNWAY = [(500.0, 200.0), (500.0, 1200.0)]          # 1000 m north, 40 m wide
TAXIWAY = [(500.0, 700.0), (700.0, 700.0), (700.0, 900.0)]   # leaves east at z 700


def _runway_lines(pieces):
    return [p for p in pieces if p.on_runway]


def _on_segment_side(points, x, z0, z1, tol=0.05):
    """Points of ``points`` on the line x = ``x`` between z0 and z1."""
    return [p for p in points if abs(p[0] - x) <= tol and z0 <= p[1] <= z1]


def _covers(points, x, z, tol=0.15):
    """True when the polyline runs through (x, z) along a straight x = const stretch."""
    for a, b in zip(points, points[1:]):
        if abs(a[0] - x) <= tol and abs(b[0] - x) <= tol and min(a[1], b[1]) - tol <= z <= max(a[1], b[1]) + tol:
            return True
    return False


def _covers_across(points, z, x, tol=0.15):
    for a, b in zip(points, points[1:]):
        if abs(a[1] - z) <= tol and abs(b[1] - z) <= tol and min(a[0], b[0]) - tol <= x <= max(a[0], b[0]) + tol:
            return True
    return False


def test_a_lone_runway_is_outlined_once():
    pieces, stats = plan_runway_borders([(RUNWAY, 40.0, True)], [], BOUNDS)
    assert len(pieces) == 1 and pieces[0].on_runway
    assert pieces[0].width == cfg.RUNWAY_BORDER_RUNWAY_WIDTH_M == 1.5
    assert stats["runway_lines"] == 1


def test_the_line_is_centred_on_the_concrete_edge():
    (piece,) = plan_runway_borders([(RUNWAY, 40.0, True)], [], BOUNDS)[0]
    pts = piece.points
    assert pts
    # Both long sides, the whole way between the corner brackets.
    for x in (480.0, 520.0):
        assert _covers(pts, x, 210.0) and _covers(pts, x, 700.0) and _covers(pts, x, 1190.0)
    # Nothing off the rectangle by more than a bracket's chamfer.
    for x, z in pts:
        on_side = abs(abs(x - 500.0) - 20.0) <= 0.15 and 200.0 - 0.15 <= z <= 1200.0 + 0.15
        on_end = abs(z - 200.0) <= 0.15 or abs(z - 1200.0) <= 0.15
        bracket = min(math.dist((x, z), c) for c in
                      ((480, 200), (520, 200), (480, 1200), (520, 1200))) <= cfg.RUNWAY_BORDER_CORNER_BRACKET_M * 1.5
        assert on_side or on_end or bracket, (x, z)


def test_the_line_crosses_both_runway_ends():
    (piece,) = plan_runway_borders([(RUNWAY, 40.0, True)], [], BOUNDS)[0]
    for z in (200.0, 1200.0):
        assert _covers_across(piece.points, z, 500.0), z


def test_corners_are_bracketed_not_pointed():
    (piece,) = plan_runway_borders([(RUNWAY, 40.0, True)], [], BOUNDS)[0]
    for corner in ((480, 200), (520, 200), (480, 1200), (520, 1200)):
        nearest = min(math.dist(p, corner) for p in piece.points)
        assert nearest == pytest.approx(cfg.RUNWAY_BORDER_CORNER_BRACKET_M, abs=0.2), corner


def test_no_gap_between_points_is_longer_than_the_limit():
    # At least as dense as Everon's line, a point every ~34 m.
    pieces, _ = plan_runway_borders([(RUNWAY, 40.0, True), (TAXIWAY, 20.0, False)], [], BOUNDS)
    assert pieces
    for piece in pieces:
        assert len(piece.points) >= 2
        gaps = [math.dist(a, b) for a, b in zip(piece.points, piece.points[1:])]
        assert max(gaps) <= min(cfg.RUNWAY_BORDER_MAX_SEGMENT_M, 34.0) + 1e-6
    runway = max(_runway_lines(pieces), key=lambda p: len(p.points))
    assert len(runway.points) >= 2077 / 34          # at least Everon's density


def test_a_loop_stops_just_short_of_its_start():
    (piece,) = plan_runway_borders([(RUNWAY, 40.0, True)], [], BOUNDS)[0]
    first, last = piece.points[0], piece.points[-1]
    assert first != last                      # no repeated point: road_entity_lines would drop it
    assert 0 < math.dist(first, last) <= cfg.RUNWAY_BORDER_LOOP_GAP_M + 1e-6


def test_a_taxiway_mouth_breaks_the_runway_line():
    pieces, _ = plan_runway_borders([(RUNWAY, 40.0, True), (TAXIWAY, 20.0, False)], [], BOUNDS)
    runway = _runway_lines(pieces)
    others = [p for p in pieces if not p.on_runway]
    assert runway and others
    # The east side is drawn either side of the taxiway, not across its mouth
    # (690..710) nor its fillets (5 m).
    for p in runway:
        assert not _covers(p.points, 520.0, 700.0)
        assert not _covers(p.points, 520.0, 687.0) and not _covers(p.points, 520.0, 713.0)
    assert any(_covers(p.points, 520.0, 600.0) for p in runway)
    assert any(_covers(p.points, 520.0, 800.0) for p in runway)
    # The west side, which nothing joins, is unbroken.
    assert any(_covers(p.points, 480.0, 700.0) for p in runway)
    # The runway's line stays on the runway: the fillet round into the
    # taxiway is the taxiway's (its width), not the runway's.
    for p in runway:
        for x, z in p.points:
            assert abs(abs(x - 500.0) - 20.0) <= 0.15 or abs(z - 200.0) <= 0.15 \
                or abs(z - 1200.0) <= 0.15 or min(
                    math.dist((x, z), c) for c in ((480, 200), (520, 200), (480, 1200), (520, 1200))
                ) <= cfg.RUNWAY_BORDER_CORNER_BRACKET_M * 1.5, (x, z)
    # The taxiway's own edges are lined, at the taxiway width.
    assert all(p.width == cfg.RUNWAY_BORDER_TAXIWAY_WIDTH_M for p in others)
    assert any(_covers_across(p.points, 710.0, 600.0) for p in others)
    assert any(_covers_across(p.points, 690.0, 600.0) for p in others)


def test_an_end_cut_by_the_map_edge_gets_no_cross_line():
    pieces, stats = plan_runway_borders([([(500.0, -100.0), (500.0, 800.0)], 40.0, True)], [], BOUNDS)
    assert pieces and stats["map_edge_runs"] == 1
    for p in pieces:
        assert not _covers_across(p.points, 0.0, 500.0)
        assert all(z >= 0.0 for _, z in p.points)
    assert any(_covers_across(p.points, 800.0, 500.0) for p in pieces)


def test_a_runway_in_two_ways_gets_no_line_where_they_join():
    a, b = [(500.0, 200.0), (500.0, 700.0)], [(500.0, 700.0), (500.0, 1200.0)]
    pieces, _ = plan_runway_borders([(a, 40.0, True), (b, 40.0, True)], [], BOUNDS)
    assert pieces
    for p in pieces:
        assert not _covers_across(p.points, 700.0, 500.0)
    assert any(_covers_across(p.points, 200.0, 500.0) for p in pieces)
    assert any(_covers_across(p.points, 1200.0, 500.0) for p in pieces)


def test_an_apron_is_outlined():
    from shapely.geometry import box
    apron = box(560.0, 400.0, 660.0, 500.0)
    pieces, _ = plan_runway_borders([(RUNWAY, 40.0, True)], [apron], BOUNDS)
    assert any(_covers_across(p.points, 450.0, 610.0) or _covers(p.points, 660.0, 450.0)
               for p in pieces if not p.on_runway)


def test_long_outlines_are_split_into_pieces_that_share_their_ends():
    pieces, _ = plan_runway_borders([(RUNWAY, 40.0, True), (TAXIWAY, 20.0, False)], [], BOUNDS,
                                    max_points=6)
    assert pieces and all(len(p.points) <= 6 for p in pieces)
    ends = {p.points[0] for p in pieces} | {p.points[-1] for p in pieces}
    joined = sum(1 for p in pieces for q in pieces if p is not q and p.points[-1] == q.points[0])
    assert joined >= len(pieces) // 2 and ends


def test_nothing_without_a_paved_line():
    assert plan_runway_borders([], [], BOUNDS) == ([], {})


def test_the_guid_is_in_the_game_database():
    from tests.vanilla_resources import load_snapshot
    assert load_snapshot()["resources"].get(cfg.RUNWAY_BORDER_PATH) == cfg.RUNWAY_BORDER_GUID


# --- end to end: OSM ways -> roads.layer -> airfield.layer --------------------

def _generator(features, size=(2048.0, 2048.0), cell=2.0):
    import numpy as np

    from services.aeroways import aeroway_road_features
    from services.coordinate_transformer import CoordinateTransformer
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.road_processor import classify_road_features, process_roads

    bbox = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}
    tr = CoordinateTransformer(bbox=bbox, crs="EPSG:3006", terrain_size_m=size)
    gj = []
    for osm_id, kind, pts, width in features:
        coords = [list(tr.local_to_wgs84(x, z)) for x, z in pts]
        gj.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                   "properties": {"osm_id": osm_id, "aeroway": kind, "surface": "concrete",
                                  "width": str(width)}})
    feats, _ = aeroway_road_features({"type": "FeatureCollection", "features": gj})
    classified = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "SE")
    roads = process_roads(classified, "SE")
    n = int(size[0] / cell) + 1
    gen = EnfusionProjectGenerator(
        map_name="BorderTest",
        metadata={"heightmap": {"dimensions": f"{n}x{n}", "grid_cell_size_m": cell},
                  "elevation": {"min_elevation_m": 50, "max_elevation_m": 60}},
        road_data=roads, transformer=tr, elevation_array=np.full((n, n), 55.0),
    )
    gen._reset_naming_state()
    gen._generate_roads_layer()
    return gen


def test_a_mapped_runway_gets_its_edge_line_written_built():
    gen = _generator([(7, "runway", [(700.0, 400.0), (700.0, 1500.0)], 40),
                      (8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)])
    text = gen._generate_airfield_layer()
    assert text is not None
    head = f'{cfg.RUNWAY_BORDER_CLASS} : "{{{cfg.RUNWAY_BORDER_GUID}}}{cfg.RUNWAY_BORDER_PATH}"'
    assert text.count(head) >= 2                      # the runway's line and the taxiway's
    assert gen.runway_border_counts["runway_lines"] >= 1
    assert gen.runway_border_counts["other_lines"] >= 1
    assert gen.runway_border_counts["written"] == text.count(head)
    # Written built, keyed to the prefab's own RoadEntity, at the line's width,
    # with RoadWidth to match so a rebuild keeps it, and no levelling.
    assert f'ID "{cfg.RUNWAY_BORDER_CHILD_ID}"' in text
    assert "RoadWidth 1.5" in text and "Width 1.5" in text
    assert "RoadWidth 1" in text and "  Width 1\n" in text
    splines = (text.count(head) + gen.skid_mark_counts.get("written", 0)
               + gen.edge_line_counts.get("written", 0))
    assert text.count("AdjustHeightMap 0") == splines
    assert text.count("SplineShapeEntity ") == splines
    # The spline sits on the ground (55 m flat).
    import re
    ys = [float(m) for m in re.findall(r"^ coords [-\d.]+ ([-\d.]+) [-\d.]+$", text, re.M)]
    assert ys and all(y == pytest.approx(55.0, abs=0.01) for y in ys)


def test_a_taxiway_alone_is_still_lined():
    gen = _generator([(8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)])
    text = gen._generate_airfield_layer()
    assert text is not None and cfg.RUNWAY_BORDER_GUID in text
    assert "Runway_CrossWalk" not in text


# --- skid marks (#462, the owner's choice: light and dark, as on Everon) -------

from services.runway_furniture import plan_skid_marks  # noqa: E402


def _zone_span(zone, start, ux, uz):
    """(from, to) of the zone, metres along the runway from ``start``."""
    s = [(x - start[0]) * ux + (z - start[1]) * uz for x, z in zone.points]
    return min(s), max(s)


def test_each_runway_end_gets_one_zone_dark_where_landing_heads_north():
    # 1000 m north-south, like Everon's 18/36.
    zones, stats = plan_skid_marks([([(1000.0, 200.0), (1000.0, 1200.0)], 40.0)], BOUNDS)
    assert len(zones) == 2 and stats == {"light": 1, "dark": 1}
    by_kind = {z.kind: z for z in zones}
    # Landing at the south end heads north (36): dark there, as on Everon.
    # Everon's own spans and widths: dark 98-230 m in, 38 m wide; light
    # 124-208 m in, 35 m wide, on its 40 m runway.
    assert _zone_span(by_kind["dark"], (1000.0, 200.0), 0.0, 1.0) == pytest.approx((98.0, 230.0))
    assert _zone_span(by_kind["light"], (1000.0, 1200.0), 0.0, -1.0) == pytest.approx((124.0, 208.0))
    assert by_kind["dark"].width == 38.0 and by_kind["light"].width == 35.0
    assert all(abs(x - 1000.0) < 1e-6 for z in zones for x, _ in z.points)   # on the centre line


def test_an_arland_length_runway_gets_a_second_light_zone_each_end():
    zones, stats = plan_skid_marks([([(200.0, 1000.0), (1450.0, 1000.0)], 60.0)], BOUNDS)
    assert len(zones) == 4 and stats["light"] == 3 and stats["dark"] == 1
    # West-east: the east end is landed on heading 270, in the north half: dark there.
    dark = [z for z in zones if z.kind == "dark"]
    assert _zone_span(dark[0], (1450.0, 1000.0), -1.0, 0.0) == pytest.approx(cfg.SKID_MARKS_FIRST_ZONE_M["dark"])
    seconds = [z for z in zones if z.kind == "light" and
               (_zone_span(z, (200.0, 1000.0), 1.0, 0.0) == pytest.approx(cfg.SKID_MARKS_SECOND_ZONE_M)
                or _zone_span(z, (1450.0, 1000.0), -1.0, 0.0) == pytest.approx(cfg.SKID_MARKS_SECOND_ZONE_M))]
    assert len(seconds) == 2


def test_no_skid_marks_on_a_short_strip_or_at_a_cut_end():
    assert plan_skid_marks([([(500.0, 500.0), (500.0, 750.0)], 20.0)], BOUNDS)[0] == []
    zones, stats = plan_skid_marks([([(500.0, -100.0), (500.0, 900.0)], 40.0)], BOUNDS)
    assert len(zones) == 1 and stats["no_threshold"] == 1
    assert min(z for _, z in zones[0].points) >= 900.0 - cfg.SKID_MARKS_ZONE_M[1] - 1e-6


def test_the_skid_guids_are_in_the_game_database():
    from tests.vanilla_resources import load_snapshot
    resources = load_snapshot()["resources"]
    for path, guid, _, _ in cfg.SKID_MARKS_PREFABS.values():
        assert resources.get(path) == guid, path


def test_a_mapped_runway_gets_its_skid_marks_written_built():
    gen = _generator([(7, "runway", [(700.0, 400.0), (700.0, 1500.0)], 40)])
    text = gen._generate_airfield_layer()
    assert text is not None
    assert gen.skid_mark_counts["written"] == 2
    for kind in ("dark", "light"):
        path, guid, child_id, _ = cfg.SKID_MARKS_PREFABS[kind]
        assert text.count(f'{cfg.SKID_MARKS_CLASS} : "{{{guid}}}{path}"') == 1
        assert f'ID "{child_id}"' in text
    assert "RoadWidth 38" in text and "  Width 38\n" in text      # dark, Everon's 38 of 40
    assert "RoadWidth 35" in text and "  Width 35\n" in text      # light, Everon's 35 of 40


# --- the white edge line (RG_Runway_Line80_01, as on Everon) -------------------

from services.runway_furniture import plan_edge_lines  # noqa: E402


def test_each_runway_gets_a_white_line_down_both_sides_inside_the_edge():
    lines, stats = plan_edge_lines([(RUNWAY, 45.0)], BOUNDS)
    assert len(lines) == 2 and stats["lines"] == 2
    xs = sorted({round(x, 3) for line in lines for x, _ in line})
    # Half the BUILT width less the inset: 22.5 - 1.0 either side of x 500.
    assert xs == [500.0 - 21.5, 500.0 + 21.5]
    for line in lines:
        zs = [z for _, z in line]
        assert min(zs) == pytest.approx(200.0) and max(zs) == pytest.approx(1200.0)
        gaps = [math.dist(a, b) for a, b in zip(line, line[1:])]
        assert max(gaps) <= min(cfg.RUNWAY_BORDER_MAX_SEGMENT_M, 34.0) + 1e-6


def test_the_white_line_sits_where_everons_does_on_a_40_m_runway():
    # Everon: 18.8-19.15 m from the centre line of its 40 m runway.
    lines, _ = plan_edge_lines([(RUNWAY, 40.0)], BOUNDS)
    offsets = {abs(round(x - 500.0, 3)) for line in lines for x, _ in line}
    assert offsets and all(18.8 <= o <= 19.15 for o in offsets)
    assert cfg.RUNWAY_EDGE_LINE_WIDTH_M == 0.9


def test_the_white_line_is_clipped_to_the_map():
    lines, _ = plan_edge_lines([([(500.0, -300.0), (500.0, 900.0)], 45.0)], BOUNDS)
    assert len(lines) == 2
    assert all(0.0 <= z <= BOUNDS[1] for line in lines for _, z in line)


def test_the_edge_line_guid_is_in_the_game_database():
    from tests.vanilla_resources import load_snapshot
    assert load_snapshot()["resources"].get(cfg.RUNWAY_EDGE_LINE_PATH) == cfg.RUNWAY_EDGE_LINE_GUID


def test_a_mapped_runway_gets_its_white_lines_written_built_and_a_taxiway_none():
    gen = _generator([(7, "runway", [(700.0, 400.0), (700.0, 1500.0)], 40),
                      (8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)])
    text = gen._generate_airfield_layer()
    assert text is not None
    head = f'{cfg.RUNWAY_EDGE_LINE_CLASS} : "{{{cfg.RUNWAY_EDGE_LINE_GUID}}}{cfg.RUNWAY_EDGE_LINE_PATH}"'
    assert text.count(head) == 2 == gen.edge_line_counts["written"]
    assert f'ID "{cfg.RUNWAY_EDGE_LINE_CHILD_ID}"' in text
    assert "RoadWidth 0.9" in text and "  Width 0.9\n" in text
    gen2 = _generator([(8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)])
    assert cfg.RUNWAY_EDGE_LINE_GUID not in (gen2._generate_airfield_layer() or "")
