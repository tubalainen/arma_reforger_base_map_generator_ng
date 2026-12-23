"""#833: a siding that loses most of its pieces to the ground is tried from
its other end, and the longer of the two is kept."""

import numpy as np

from services import rail_track as rt
from tests.test_rail_sidings import MAIN_Z, _branch, _local, _sidings
from tests.test_rail_track import _ground, _plan, _rail, _straight, transformer  # noqa: F401


SPUR_X = 1140.0


def _loop(transformer, x0=600.0, length=500.0):
    """A passing loop north of the main line, both ends on it."""
    pts = _local(transformer, _branch(transformer, x0=x0, length=length))
    return _rail(transformer, pts + [(pts[-1][0] + 60.0, MAIN_Z)], service="siding")


def _hole(x0, x1):
    """Flat ground, 5 m lower between x0 and x1 north of the main line."""
    return _ground(lambda x, z: np.where((x > x0) & (x < x1) & (z > MAIN_Z + 5.0), 35.0, 40.0))


def _records(out):
    return out["summary"]["sidings"]["records"]



def test_the_loop_is_laid_from_its_other_end(transformer):
    whole = _records(_plan(transformer, _straight(transformer), _loop(transformer)))[0]
    assert whole["x"] < 700.0            # on flat ground it starts in the west
    out = _plan(transformer, _straight(transformer), _loop(transformer), ground=_hole(700.0, 760.0))
    rec, = _records(out)
    assert rec["x"] > 900.0
    assert rec["laid_m"] > 0.5 * whole["laid_m"]
    assert len(_sidings(out)) == rec["pieces"] - 1
    # The main line has all its track.
    plain = _plan(transformer, _straight(transformer), ground=_hole(700.0, 760.0))
    length = lambda o: sum(rt.RAIL_PIECES[e["key"]].length_m for e in o["entities"] if e["line"] == 0)  # noqa: E731
    assert abs(length(out) - length(plain)) < 0.01


def test_a_loop_that_keeps_most_of_its_length_stays(transformer):
    out = _plan(transformer, _straight(transformer), _loop(transformer), ground=_hole(980.0, 1020.0))
    rec, = _records(out)
    assert rec["x"] < 700.0 and rec["pieces_dropped"] > 0


def test_the_first_end_stays_when_the_other_is_no_longer(transformer):
    ground = _ground(lambda x, z: np.where((x > 700.0) & (x < 1060.0) & (z > MAIN_Z + 5.0), 35.0, 40.0))
    out = _plan(transformer, _straight(transformer), _loop(transformer), ground=ground)
    assert _records(out)[0]["x"] < 700.0


def test_a_siding_with_one_end_is_laid_as_before(transformer):
    out = _plan(transformer, _straight(transformer), _branch(transformer), ground=_hole(700.0, 760.0))
    rec, = _records(out)
    assert rec["x"] < 700.0 and rec["pieces_dropped"] > 0


def test_no_other_siding_gets_shorter(transformer, monkeypatch):
    """A spur leaves the line close to the loop's other end: turning the loop
    round would take its room."""
    features = (_straight(transformer), _loop(transformer), _branch(transformer, x0=SPUR_X, length=300.0))
    ground = _hole(700.0, 760.0)
    out = _records(_plan(transformer, *features, ground=ground))
    monkeypatch.setattr(rt, "_SIDING_OTHER_END_SHARE", 0.0)
    before = _records(_plan(transformer, *features, ground=ground))
    spur = max(before, key=lambda r: r["x"])
    assert len(before) == 2 and spur["laid_m"] > 100.0
    assert any(abs(r["x"] - spur["x"]) < 1.0 and r["laid_m"] >= spur["laid_m"] - 0.1 for r in out)
