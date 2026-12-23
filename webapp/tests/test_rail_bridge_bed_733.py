"""
The railway at a bridge: over water (#733), and dry but mapped too short (#786).

Bergensbanen at Reimegrend falls 2 % through two short bridges. The bed's
smoothing had ground on one side only at a bridge's end and flattened out: the
bed ended 1.3-1.5 m high above each bridge and as much low below it, the 40 m
deck between was 4.3-4.7 degrees steep, and neither bridge got a span.
"""

import numpy as np
import pytest

from config.railways import RAIL_BANK_FILL_M, RAIL_BRIDGE_PROP
from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services import rail_bed
from services import rail_track as rt
from services.coordinate_transformer import CoordinateTransformer
from services.forest_planter import TerrainHeights
from services.railways import bed_features, rail_kind
from services.road_bed import build_road_bed

CELL = 2.0
N = 1025
SIZE = (2048.0, 2048.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}
GRADE = 0.02
Z = 1000.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _terrain(streams, grade=GRADE):
    """Ground falling east at ``grade``, with a valley 7 m deep at each of
    ``streams``: 30 m from bank to bank, the water 12 m wide in it. Returns
    ``(terrain, water mask)``."""
    x, _ = _grid()
    ground = 80.0 - grade * x
    water = np.zeros(x.shape, dtype=bool)
    for at in streams:
        ground = ground - 7.0 * np.clip((15.0 - np.abs(x - at)) / 10.0, 0.0, 1.0)
        water |= np.abs(x - at) <= 6.0
    return ground.astype(np.float32), water


def _way(transformer, x0, x1, **tags):
    xs = np.append(np.arange(x0, x1, 20.0), x1)
    props = {"railway": "rail", "bridge": "no", "tunnel": "no", **tags}
    props["rail_kind"] = rail_kind(props)
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "LineString", "coordinates": [list(transformer.local_to_wgs84(float(x), Z)) for x in xs]}}


def _line(transformer, streams, half=7.0):
    """The line, with an OSM bridge 14 m (twice ``half``) long over each stream."""
    out, at = [], 100.0
    for s in streams:
        out += [_way(transformer, at, s - half), _way(transformer, s - half, s + half, bridge="yes")]
        at = s + half
    return {"type": "FeatureCollection", "features": out + [_way(transformer, at, 1900.0)]}


def _bedded(transformer, streams, grade=GRADE):
    before, water = _terrain(streams, grade)
    line = _line(transformer, streams)
    after, _ = build_road_bed(before, bed_features(line, track=True), transformer, CELL, protect_mask=water)
    return line, before, after, water


def _along(terrain, xs):
    return TerrainHeights(terrain, CELL).at(np.asarray(xs, dtype=float), np.full(len(xs), Z))


@pytest.mark.parametrize("streams", [(1000.0,), (900.0, 1160.0)])
class TestABridgeOnAGrade:
    def test_the_bed_keeps_the_lines_grade_up_to_the_bridge(self, transformer, streams):
        _, _, after, _ = _bedded(transformer, streams)
        for s in streams:
            for side in (-1, 1):
                xs = s + side * np.arange(20.0, 200.0, 4.0)
                xs = xs[np.min(np.abs(xs[:, None] - np.array(streams)), axis=1) >= 20.0]
                # Before: 1.4 m off the line at the bank.
                assert np.abs(_along(after, xs) - (80.0 - GRADE * xs)).max() < 0.15

    def test_each_bridge_gets_a_span_on_the_grade_that_meets_the_bed(self, transformer, streams):
        line, _, after, _ = _bedded(transformer, streams)
        out = rt.plan_track(line, transformer, [], TerrainHeights(after, CELL), SIZE)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert len(spans) == len(streams)
        s = out["summary"]
        assert s["pieces_too_steep"] == 0 and s["pieces_off_ground"] == 0 and not s["gaps"]
        for e in spans:
            assert abs(e["pitch"]) == pytest.approx(np.degrees(np.arctan(GRADE)), abs=0.3)
            for x, y, _ in (e["start3"], e["end3"]):
                assert y - 0.752 == pytest.approx(float(_along(after, [x])[0]), abs=0.1)
        # The track runs on through the bridges, every piece from the last.
        ents = sorted(out["entities"], key=lambda e: e["s"])
        assert all(np.allclose(a["end3"], b["start3"], atol=1e-4) for a, b in zip(ents, ents[1:]))

    def test_the_water_and_the_valley_keep_their_ground(self, transformer, streams):
        _, before, after, water = _bedded(transformer, streams)
        assert np.array_equal(before[water], after[water])
        x, _ = _grid()
        for s in streams:
            low = np.abs(x - s) <= 10.0             # 3.5 m and more under the line
            assert np.abs(after[low] - before[low]).max() < 0.1


def _no_hook(monkeypatch):
    monkeypatch.setattr(rail_bed, "carry_over_bridges", lambda *a: 0)
    monkeypatch.setattr(rail_bed, "open_banks", lambda lay, *a: lay)


def _road(transformer, points):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
        list(transformer.local_to_wgs84(float(x), float(z))) for x, z in points]},
        "properties": {"highway": "residential", ROAD_SURFACE_PROP: "asphalt", ROAD_WIDTH_PROP: 6.0}}


def _with_road(transformer, road):
    before, stream = _terrain((1000.0,))
    feats = bed_features(_line(transformer, (1000.0,)), track=True)
    feats["features"].append(road)
    return build_road_bed(before, feats, transformer, CELL, protect_mask=stream)[0]


class TestRoadsNearTheBridge:
    def test_a_map_without_rail_is_byte_identical(self, transformer, monkeypatch):
        before, water = _terrain((1000.0,))
        roads = {"type": "FeatureCollection", "features": [
            _road(transformer, [(x, Z) for x in range(700, 1301, 20)]),
            _road(transformer, [(900.0, z) for z in range(800, 1201, 20)])]}
        after, _ = build_road_bed(before, roads, transformer, CELL, protect_mask=water)
        _no_hook(monkeypatch)
        plain, _ = build_road_bed(before, roads, transformer, CELL, protect_mask=water)
        assert after.tobytes() == plain.tobytes() and not np.array_equal(after, before)

    @pytest.mark.parametrize("name, xs, zs", [
        ("beside", np.arange(860.0, 975.0, 10.0), 1016.0),   # along the line, up to the bank
        ("level crossing", 953.0, np.arange(900.0, 1101.0, 10.0)),
        ("under the bridge", 988.0, np.arange(900.0, 1101.0, 10.0)),
    ])
    def test_the_roads_own_height_does_not_change(self, transformer, monkeypatch, name, xs, zs):
        xs, zs = np.broadcast_arrays(xs, zs)
        road = _road(transformer, list(zip(xs, zs)))
        if name == "level crossing":
            shared = list(transformer.local_to_wgs84(953.0, Z))
            monkeypatch.setattr("tests.test_rail_bridge_bed_733._line", _line_through(953.0))
            road["geometry"]["coordinates"][10] = shared
        s = np.linspace(0, len(xs) - 1, 200)
        px, pz = np.interp(s, np.arange(len(xs)), xs), np.interp(s, np.arange(len(xs)), zs)
        after = TerrainHeights(_with_road(transformer, road), CELL).at(px, pz)
        _no_hook(monkeypatch)
        plain = TerrainHeights(_with_road(transformer, road), CELL).at(px, pz)
        assert np.abs(after - plain).max() < 0.05


def _line_through(x):
    """``_line`` with a vertex of the approach at ``x`` (a level crossing)."""
    def line(transformer, streams):
        s, = streams
        return {"type": "FeatureCollection", "features": [
            _way(transformer, 100.0, x), _way(transformer, x, s - 7.0),
            _way(transformer, s - 7.0, s + 7.0, bridge="yes"), _way(transformer, s + 7.0, 1900.0)]}
    return line


class TestScope:
    def test_further_off_than_the_kernel_reaches_nothing_moves(self, transformer, monkeypatch):
        _, _, after, _ = _bedded(transformer, (1000.0,))
        monkeypatch.setattr(rail_bed, "_links", lambda pieces: {})
        _, _, plain, _ = _bedded(transformer, (1000.0,))
        x, _ = _grid()
        assert np.abs(after - plain).max() > 1.0
        assert np.abs((after - plain)[np.abs(x - 1000.0) > 440.0]).max() < 0.01

    def test_a_dry_bridge_with_its_ends_on_the_line_is_left_as_it_was(self, transformer, monkeypatch):
        """A bridge over a road or a valley, mapped from bank to bank."""
        before, _ = _terrain((1000.0,))
        feats = bed_features(_line(transformer, (1000.0,), half=18.0), track=True)
        assert sum(RAIL_BRIDGE_PROP in f["properties"] for f in feats["features"]) == 2
        after, _ = build_road_bed(before, feats, transformer, CELL)
        monkeypatch.setattr(rail_bed, "_links", lambda pieces: {})
        plain, _ = build_road_bed(before, feats, transformer, CELL)
        assert np.array_equal(after, plain)

    @pytest.mark.parametrize("half", [7.0, 13.0])
    def test_a_dry_bridge_mapped_too_short_does_not_draw_the_bed_down(self, transformer, monkeypatch, half):
        """#786, Bergensbanen at Geilo: the bridge over a road ends 2 m down
        the underpass's side, and the bed sank towards it from 100 m away."""
        before, _ = _terrain((1000.0,))
        feats = bed_features(_line(transformer, (1000.0,), half=half), track=True)
        off = np.append(np.arange(850.0, 983.0, 4.0), np.arange(1018.0, 1150.0, 4.0))

        def low():
            after, _ = build_road_bed(before, feats, transformer, CELL)
            return (80.0 - GRADE * off - _along(after, off)).max(), after

        depth, after = low()
        assert depth < 0.3
        # The floor under the deck, where the road runs, is not filled.
        floor = np.arange(996.0, 1005.0, 1.0)
        assert np.abs(_along(after, floor) - _along(before, floor)).max() < 0.05
        monkeypatch.setattr(rail_bed, "_links", lambda pieces: {})
        assert low()[0] > 0.8

    def test_a_point_where_two_bridges_end_is_left_out(self, transformer):
        line = _line(transformer, (1000.0,))
        ends = rail_bed.bridge_ends(line)
        assert len(ends) == 2
        second = _way(transformer, 993.0, 1007.0, bridge="yes")
        second["geometry"]["coordinates"][-1] = list(transformer.local_to_wgs84(1007.0, Z + 5.0))
        line["features"] += [second, _way(transformer, 960.0, 993.0, bridge="yes")]
        assert rail_bed._key(transformer.local_to_wgs84(993.0, Z)) not in rail_bed.bridge_ends(line)

    def test_the_bank_is_topped_up_no_deeper_than_the_limit(self, transformer):
        _, before, after, _ = _bedded(transformer, (1000.0,))
        rise = _along(after, np.arange(960.0, 1041.0, 1.0)) - _along(before, np.arange(960.0, 1041.0, 1.0))
        assert 0.3 < rise.max() <= RAIL_BANK_FILL_M + 0.1


def test_a_gap_that_fits_one_span_gets_one(transformer):
    """27 m from bank to bank (Reimegrend): the 10 m start window asked for a
    second span, which lay on solid ground."""
    tl = rt.TrackLine(line=rt._Line([(100.0, Z), (1900.0, Z)]))
    tl.bridges = [(800.0, 827.0)]
    anchor, = rt._anchors(tl)
    assert anchor.keys == ("bridge_40",)
    assert anchor.hi - anchor.lo >= 5.0


@pytest.mark.parametrize("length", [60.0, 130.0])
def test_a_deck_of_several_spans_on_a_grade_stands_on_its_banks(transformer, length):
    """Its piers stand in the valley. Read as ground, they moved the median
    of the joints down the grade and the deck's lower end 0.8 m into the bank."""
    x, _ = _grid()
    a, b = 1000.0 - length / 2.0, 1000.0 + length / 2.0
    ground = 80.0 - GRADE * x - 7.0 * ((x > a + 1.0) & (x < b - 1.0))
    line = {"type": "FeatureCollection", "features": [
        _way(transformer, 100.0, a), _way(transformer, a, b, bridge="yes"), _way(transformer, b, 1900.0)]}
    out = rt.plan_track(line, transformer, [], TerrainHeights(ground, CELL), SIZE)
    spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
    assert len(spans) >= 2
    for e in spans:
        for px, py, _ in (e["start3"], e["end3"]):
            assert py - 0.752 == pytest.approx(80.0 - GRADE * px, abs=0.05)
