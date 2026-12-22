"""
#555 / importer Q-019: no forest outline may cross itself as Enfusion draws it.

The in-game map export fills each forest from the closed Catmull-Rom curve
through its ShapePoints, the repeated closing point included. Where that
curve crossed itself (rect143 ``Forest_Pine_NE_001``, control points 58-60)
a wedge of 15.7 % of the map lost its forest in the raster.

The fixture is that outline as v1.43.0 wrote it. The tests:

1. presence: the drawn-curve model finds the crossing at points 58-60 in the
   fixture, and finds nothing on a plain square (the model is not just
   reporting every shape);
2. the repair clears every crossing and keeps the forest area;
3. through the real emitter: with the repair switched off the written
   outline still crosses (the fixture reaches the writer intact), with it
   on the written outline does not.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.closed_spline import (  # noqa: E402
    DRAWN_SAMPLES_VERIFY,
    ring_area_change,
    ring_crossings,
    untangle_closed_ring,
)

FIXTURE = WEBAPP_DIR / "tests" / "fixtures" / "rect143_forest_pine_ne_001.json"


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _as_ring(points):
    return [{"x": float(x), "y": 0.0, "z": float(z)} for x, z in points]


def _xz(ring):
    return [(p["x"], p["z"]) for p in ring]


# --------------------------------------------------------------------------
# 1. The model finds the known crossing (presence first).
# --------------------------------------------------------------------------

def test_model_finds_the_rect143_spike():
    pts = _fixture()["points"]
    crossings = ring_crossings(pts, DRAWN_SAMPLES_VERIFY)
    assert crossings, "the drawn-curve model must see rect143's self-crossing"
    # The importer's crossing: segment 58->59 against 60->61.
    assert any(58 <= a < 59 and 60 <= b < 61 for a, b in crossings), crossings


def test_model_finds_nothing_on_a_clean_square():
    square = [(0, 0), (500, 0), (500, 500), (0, 500)]
    assert ring_crossings(square, DRAWN_SAMPLES_VERIFY) == []


def test_closing_point_is_part_of_the_curve():
    """A sharp corner at the seam makes a loop only because the closing
    point is drawn as a real control point."""
    from services.closed_spline import curve_crossings, drawn_curve

    # Forest_Deciduous_SE_003 on SE_59N_13E (v1.43.0): its curve crosses
    # itself next to the seam, and only with the closing point drawn.
    ring = [
        (4750.741, 1375.845), (4714.374, 1218.716), (4641.269, 1098.985),
        (4625.123, 1053.97), (4594.192, 1013.993), (4569.51, 1056.284),
        (4570.992, 1113.756), (4579.219, 1132.687), (4673.08, 1261.776),
        (4700.231, 1398.392), (4792.788, 1603.77), (4778.541, 1694.765),
        (4857.944, 1593.056), (4768.661, 1427.109),
    ]
    with_dup = curve_crossings(drawn_curve(ring + [ring[0]], DRAWN_SAMPLES_VERIFY))
    without = curve_crossings(drawn_curve(ring, DRAWN_SAMPLES_VERIFY))
    assert with_dup and not without
    assert ring_crossings(ring, DRAWN_SAMPLES_VERIFY) == [
        (a / DRAWN_SAMPLES_VERIFY, b / DRAWN_SAMPLES_VERIFY) for a, b in with_dup
    ]


# --------------------------------------------------------------------------
# 2. The repair.
# --------------------------------------------------------------------------

def test_untangle_clears_rect143_and_keeps_its_area():
    data = _fixture()
    ring = _as_ring(data["points"])
    fixed = untangle_closed_ring(ring, max_pts=120, name="Forest_Pine_NE_001")
    assert ring_crossings(_xz(fixed), DRAWN_SAMPLES_VERIFY) == []
    # 11.8 km² of forest: only the spike's few hundred m² may go.
    assert abs(ring_area_change(ring, fixed)) < 1500.0
    # The spike at point 59 is gone, every other point is kept.
    kept = set(_xz(fixed))
    spike = tuple(data["points"][59])
    assert spike not in kept
    lost = [p for p in map(tuple, data["points"]) if p not in kept]
    assert lost == [spike]


def test_untangle_leaves_a_clean_ring_alone():
    ring = _as_ring([(0, 0), (500, 0), (500, 500), (0, 500)])
    assert untangle_closed_ring(ring, max_pts=120) is ring


def test_untangle_keeps_a_thin_peninsula_by_adding_points():
    """An 8 m wide, 300 m long tongue of forest: the curve's overshoot
    crosses the tongue, and no vertex is a small spike. The fix must add
    points (area unchanged), not cut the tongue off."""
    ring = _as_ring([
        (0, 0), (300, 0), (300, 100), (600, 100), (600, 108),
        (300, 108), (300, 300), (0, 300),
    ])
    assert ring_crossings(_xz(ring), DRAWN_SAMPLES_VERIFY)
    fixed = untangle_closed_ring(ring, max_pts=120)
    assert ring_crossings(_xz(fixed), DRAWN_SAMPLES_VERIFY) == []
    assert abs(ring_area_change(ring, fixed)) < 1.0
    assert len(fixed) > len(ring)


# --------------------------------------------------------------------------
# 3. Through the emitter, as written to vegetation.layer.
# --------------------------------------------------------------------------

class _MetreTransformer:
    """lon/lat are already local metres / 1000 (like the layer tests)."""

    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def _rect143_generator():
    from services.enfusion_project_generator import EnfusionProjectGenerator

    pts = _fixture()["points"]
    ring = [[x / 1000.0, z / 1000.0] for x, z in pts]
    ring.append(ring[0])
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            # 5888 x 3072 m, 2 m cells, like rect143.
            "heightmap": {"dimensions": "2945x1537", "grid_cell_size_m": 2.0},
            "elevation": {
                "min_elevation_m": 0, "max_elevation_m": 100,
                "height_scale": 0.03125, "height_offset": 0,
            },
            "input": {"bbox": {"south": 0.0, "north": 3.072,
                               "west": 0.0, "east": 5.888}},
        },
        transformer=_MetreTransformer(),
        elevation_array=None,
        forest_features={"type": "FeatureCollection", "features": [{
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"landuse": "forest", "leaf_type": "needleleaved"},
        }]},
    )
    gen._reset_naming_state()
    gen.plant_trees = False
    return gen


_BLOCK = re.compile(
    r"SplineShapeEntity (Forest_\S+) \{.*?\n coords (\S+) \S+ (\S+)\n"
    r" Points \{\n(.*?)\n \}", re.S,
)
_POS = re.compile(r"Position (\S+) \S+ (\S+)")


def _written_outlines(layer: str) -> dict:
    """Each forest's ShapePoints as written (absolute x, z), closing point
    included, exactly what Enfusion draws."""
    out = {}
    for name, ox, oz, body in _BLOCK.findall(layer):
        out[name] = [
            (float(ox) + float(x), float(oz) + float(z))
            for x, z in _POS.findall(body)
        ]
    return out


def _drawn_crossings(written):
    from services.closed_spline import curve_crossings, drawn_curve

    return curve_crossings(drawn_curve(written, DRAWN_SAMPLES_VERIFY))


def test_emitter_reaches_the_spike_without_the_fix(monkeypatch):
    """Presence: with the repair switched off, the outline the emitter
    writes for the fixture still crosses itself. Otherwise the next test
    would pass on a ring the spike never reached."""
    import services.enfusion_project_generator as epg

    monkeypatch.setattr(epg, "untangle_closed_ring", lambda ring, *a, **k: ring)
    outlines = _written_outlines(_rect143_generator()._generate_vegetation_layer())
    assert outlines, "no forest outline written"
    assert any(_drawn_crossings(w) for w in outlines.values())


def test_written_forest_outlines_do_not_cross_themselves():
    outlines = _written_outlines(_rect143_generator()._generate_vegetation_layer())
    assert outlines, "no forest outline written"
    for name, written in outlines.items():
        assert written[0] == pytest.approx(written[-1], abs=0.01), name
        assert _drawn_crossings(written) == [], name


def _crossings_asked_of_the_index(curve):
    """The check as it was: every segment asked of the index with the
    predicate. Slow (the index prepares each segment), kept as the reference."""
    import numpy as np
    import shapely

    segs = shapely.linestrings(np.stack([curve, np.roll(curve, -1, axis=0)], axis=1))
    left, right = shapely.STRtree(segs).query(segs, predicate="crosses")
    m = len(curve)
    return sorted({(i, j) for i, j in zip(left.tolist(), right.tolist())
                   if i < j and j - i != 1 and not (i == 0 and j == m - 1)})


@pytest.mark.parametrize("seed", range(4))
def test_the_box_first_check_finds_the_same_crossings(seed):
    """Same pairs as the index asked with the predicate, on smooth rings
    (none), tangled ones (many) and rings with the closing point written twice."""
    import numpy as np

    from services.closed_spline import curve_crossings, drawn_curve

    rng = np.random.default_rng(seed)
    clean = tangled = pairs = 0
    for k in range(24):
        n = int(rng.integers(6, 90))
        if k % 3 == 0:                      # a smooth ring: no crossing
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            r = 200 + 10 * np.sin(3 * ang + rng.uniform(0, 6))
        else:
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            r = 200 + rng.normal(0, (4.0, 14.0)[k % 2], n)
        pts = np.c_[np.cos(ang) * r, np.sin(ang) * r]
        if k % 4 == 0:
            pts = np.vstack([pts, pts[:1]])
        curve = drawn_curve(pts, 16)
        want = _crossings_asked_of_the_index(curve)
        assert curve_crossings(curve) == want
        clean += not want
        tangled += bool(want)
        pairs += len(want)
    assert clean >= 3 and tangled >= 3 and pairs > 20, "populated: both kinds of ring"
