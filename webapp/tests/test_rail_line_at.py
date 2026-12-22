"""``_Line.at`` is np.interp over the line's stations, to the last bit.

The chaining search asks it millions of times; it was two np.interp calls
per point. The bisection that replaced them has to give the same floats, or
a piece could land on the other side of a tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from services.rail_track import _Line


def _reference(line: _Line, s: float) -> tuple[float, float]:
    s = min(max(s, 0.0), line.length)
    return (float(np.interp(s, line.cum, line.p[:, 0])),
            float(np.interp(s, line.cum, line.p[:, 1])))


def _wiggly(seed: int, n: int = 400) -> _Line:
    rng = np.random.default_rng(seed)
    steps = rng.uniform(0.05, 40.0, (n, 2)) * rng.choice([-1.0, 1.0], (n, 2))
    pts = np.cumsum(steps, axis=0) + rng.uniform(0, 30000, 2)
    return _Line(pts)


@pytest.mark.parametrize("seed", range(8))
def test_random_stations_match_np_interp_exactly(seed):
    line = _wiggly(seed)
    rng = np.random.default_rng(100 + seed)
    for s in rng.uniform(-50.0, line.length + 50.0, 20000):
        assert line.at(float(s)) == _reference(line, float(s))


def test_the_vertices_and_their_neighbours_match_exactly():
    line = _wiggly(42)
    for c in line.cum:
        for s in (float(c), float(np.nextafter(c, -np.inf)), float(np.nextafter(c, np.inf))):
            assert line.at(s) == _reference(line, s)


def test_the_ends_and_beyond():
    line = _Line([(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)])
    assert line.at(-3.0) == (0.0, 0.0)
    assert line.at(0.0) == (0.0, 0.0)
    assert line.at(15.0) == (10.0, 5.0)
    assert line.at(99.0) == (10.0, 5.0)
    assert line.at(12.5) == (10.0, 2.5)
    assert isinstance(line.at(12.5)[0], float)


def test_a_repeated_point_is_no_trouble():
    """A zero-length segment: two equal stations."""
    line = _Line([(0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    for s in np.linspace(-1.0, 21.0, 221):
        assert line.at(float(s)) == _reference(line, float(s))


def test_heading_still_reads_the_line():
    line = _Line([(0.0, 0.0), (0.0, 100.0), (100.0, 100.0)])
    assert line.heading(50.0) == pytest.approx(0.0)
    assert line.heading(150.0) == pytest.approx(90.0)
