"""The wall generator's port lays the same pieces without numpy's bookkeeping.

``lay_wall`` asked ``np.cross`` for the right-hand side of every two metres
of fence (thirty microseconds of axis handling round six multiplications),
took the same segment's length twice and found each length group's longest
piece again for every piece laid. The arithmetic is the same, term for term;
the old loop is kept here as the reference.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import numpy as np
import pytest

from config.barriers import FAMILIES, WallFamily, WallPiece
from services import barriers as br
from services.barriers import PlacedPiece, _norm, _trim_past_end, _yaw_deg


def _old_lay_wall(points: Sequence[Sequence[float]], family: WallFamily, seed: int) -> list[PlacedPiece]:
    """``lay_wall`` as it was (commit 9277ca2), word for word."""
    anchors = [np.asarray(p, dtype=np.float64) for p in points]
    n = len(anchors)
    if n < 2 or not family.groups:
        return []
    rng = random.Random(seed)
    smallest = family.groups[0].length
    if smallest <= 0:
        return []
    up = np.array([0.0, 1.0, 0.0])
    placed: list[PlacedPiece] = []
    last_len = family.last.length if family.last is not None else 0.0

    def place(piece: Optional[WallPiece], pos: np.ndarray, d: np.ndarray, pre: float,
              post: float, length: float, offset_right: np.ndarray, offset_up: float) -> np.ndarray:
        if piece is None:
            return pos
        pos = pos + d * pre
        at = pos + offset_right
        flat = math.hypot(float(d[0]), float(d[2]))
        placed.append(PlacedPiece(
            piece, float(at[0]), float(at[1]) + offset_up, float(at[2]),
            _yaw_deg(d, family.use_x_forward, family.rotate180),
            -math.degrees(math.atan2(float(d[1]), flat)) if family.pitch_along else 0.0,
        ))
        return pos + d * max(0.1, length + post)

    start = anchors[0].copy()
    direction = None
    for i in range(n):
        last_point = i == n - 1
        last_segment = i == n - 2
        if last_point:
            break
        to = anchors[i + 1]
        direction = _norm(to - start)
        remaining = float(np.linalg.norm(to - start)) + family.overshoot
        right = np.cross(direction, up)
        first_pass = True
        exhausted = False
        while not exhausted:
            pre, post = family.pre_padding, family.post_padding
            best: Optional[WallPiece] = None
            best_len = 0.0
            offset_right = np.zeros(3)
            offset_up = 0.0
            if i == 0 and first_pass and family.first is not None:
                best = family.first
                best_len = best.length
                pre, post = family.first_pre, family.first_post
                offset_right = right * family.first_offset_right
                offset_up = family.first_offset_up
            else:
                group = family.group_under(remaining)
                if group is not None:
                    pick = group.pick(rng.random())
                    best = pick
                    best_len = pick.length
                    pre += pick.pre
                    post += pick.post
            if best is None and not (i == 0 and first_pass):
                exhausted_now = True
            else:
                exhausted_now = False
            if best_len + family.pre_padding <= 0:
                pre = 0.0
            if not family.pre_pad_first and first_pass:
                pre = 0.0
            start = place(best, start, direction, pre, post, best_len, offset_right, offset_up)
            remaining -= best_len + pre + post
            place_last = last_segment and family.last is not None
            need = smallest + (last_len if place_last else 0.0)
            if remaining < need or exhausted_now:
                exhausted = True
            if exhausted and place_last:
                lpre = family.last_pre
                start = place(family.last, start, direction, lpre, 0.0, last_len,
                              right * family.last_offset_right, family.last_offset_up)
                remaining -= last_len + lpre
            first_pass = False
    return _trim_past_end(placed, anchors, family)


def _written(pieces: list[PlacedPiece]) -> list:
    """Every number as its shortest round-trip text: -0.0 is not 0.0."""
    return [(p.piece, repr(p.x), repr(p.y), repr(p.z), repr(p.yaw), repr(p.pitch)) for p in pieces]


def _line(rng, shape: str) -> list:
    """A fence line in its own frame: its first point at the origin, a point
    every two metres or so as ``_densify`` leaves it."""
    n = int(rng.integers(2, 40))
    if shape == "east":            # along +X: zero components, signed zeros
        steps = np.column_stack([rng.uniform(0.5, 4.0, n), np.zeros(n), np.zeros(n)])
    elif shape == "south":         # along -Z, level
        steps = np.column_stack([np.zeros(n), np.zeros(n), -rng.uniform(0.5, 4.0, n)])
    elif shape == "west_downhill":
        steps = np.column_stack([-rng.uniform(0.5, 4.0, n), -rng.uniform(0.0, 1.0, n), -np.zeros(n)])
    else:
        heading = rng.uniform(0, 2 * math.pi) + np.cumsum(rng.normal(0, 0.25, n))
        length = rng.uniform(0.3, 2.2, n)
        steps = np.column_stack([np.sin(heading) * length, rng.normal(0, 0.25, n), np.cos(heading) * length])
        if shape == "stalled":     # a point twice, and a step straight up
            steps[n // 2] = 0.0
            steps[n // 3] = (0.0, 0.7, 0.0)
    pts = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    return [tuple(p) for p in pts.tolist()]


class TestRightOf:
    def test_is_numpys_cross_with_up_to_the_bit(self):
        rng = np.random.default_rng(3)
        up = np.array([0.0, 1.0, 0.0])
        zeros = 0
        for _ in range(20000):
            d = rng.normal(size=3) * rng.choice([1e-6, 1.0, 1e6])
            if rng.random() < 0.3:
                d[rng.integers(3)] = rng.choice([0.0, -0.0])
                zeros += 1
            assert br._right_of(d).tobytes() == np.cross(d, up).tobytes()
        assert zeros > 4000
        for d in ([0.0, 0.0, 0.0], [-0.0, -0.0, -0.0], [1.0, 0.0, -0.0], [-0.0, 1.0, 0.0]):
            d = np.array(d)
            assert br._right_of(d).tobytes() == np.cross(d, up).tobytes()


class TestLayWall:
    @pytest.mark.parametrize("key", sorted(FAMILIES))
    def test_every_family_lays_the_pieces_it_laid(self, key):
        family = FAMILIES[key]
        rng = np.random.default_rng(sorted(FAMILIES).index(key))
        pieces = runs = 0
        for k in range(60):
            for shape in ("east", "south", "west_downhill", "winding", "winding", "stalled"):
                line = _line(rng, shape)
                seed = int(rng.integers(0, 2 ** 32))
                want = _old_lay_wall(line, family, seed)
                got = br.lay_wall(line, family, seed)
                assert _written(got) == _written(want), (key, shape, k)
                pieces += len(want)
                runs += bool(want)
        # The control: the lines are long enough to be laid.
        assert runs > 200 and pieces > 1500, (key, runs, pieces)

    def test_the_families_with_a_first_or_a_last_piece_are_among_them(self):
        assert any(f.first is not None for f in FAMILIES.values())
        assert any(f.last is not None for f in FAMILIES.values())
        assert any(len(f.groups) > 1 for f in FAMILIES.values())

    @pytest.mark.parametrize("change", [
        {"pitch_along": True},
        {"rotate180": True, "use_x_forward": False},
        {"first_offset_right": 0.35, "last_offset_right": -0.2, "first_offset_up": 0.1, "pitch_along": True},
        {"pre_padding": 0.15, "post_padding": 0.05, "overshoot": 0.0},
    ])
    def test_what_no_vanilla_family_sets(self, change):
        """A piece tilted along its segment, turned about, set off to the
        right (the only use of the right-hand side) or padded."""
        import dataclasses

        rng = np.random.default_rng(len(change))
        pieces = 0
        for key in ("stone_wall_01", "crash_barrier_e_01", "wooden_fence_01"):
            family = dataclasses.replace(FAMILIES[key], **change)
            for k in range(40):
                for shape in ("east", "south", "west_downhill", "winding", "stalled"):
                    line = _line(rng, shape)
                    seed = int(rng.integers(0, 2 ** 32))
                    want = _old_lay_wall(line, family, seed)
                    assert _written(br.lay_wall(line, family, seed)) == _written(want), (key, shape, k)
                    pieces += len(want)
        assert pieces > 2000
        if "first_offset_right" in change:
            # The control: the offset moves the first piece off its line.
            family = dataclasses.replace(FAMILIES["stone_wall_01"], **change)
            line = [(0.0, 0.0, 0.0), (0.0, 0.0, 30.0)]
            assert br.lay_wall(line, family, 1)[0].x != br.lay_wall(line, FAMILIES["stone_wall_01"], 1)[0].x

    def test_a_group_as_long_as_what_is_left_is_not_under_it(self):
        """``group_under`` is strict: with exactly a group's length left, the
        next shorter group is laid."""
        import dataclasses

        for key in sorted(FAMILIES):
            base = FAMILIES[key]
            if len(base.groups) < 2:
                continue
            family = dataclasses.replace(base, overshoot=0.0, first=None, pre_padding=0.0)
            longest = family.groups[-1].length
            exact = [(0.0, 0.0, 0.0), (0.0, 0.0, longest)]
            longer = [(0.0, 0.0, 0.0), (0.0, 0.0, longest + 0.25)]
            for seed in range(8):
                assert _written(br.lay_wall(exact, family, seed)) == _written(_old_lay_wall(exact, family, seed))
                assert _written(br.lay_wall(longer, family, seed)) == _written(_old_lay_wall(longer, family, seed))
            # The control: the hair more is what lets the longest group in.
            first_exact = _old_lay_wall(exact, family, 0)[0].piece
            first_longer = _old_lay_wall(longer, family, 0)[0].piece
            assert first_longer in family.groups[-1].pieces
            assert first_exact not in family.groups[-1].pieces, key

    def test_too_short_or_empty(self):
        family = next(iter(FAMILIES.values()))
        for line in ([], [(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
                     [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0)]):
            assert _written(br.lay_wall(line, family, 5)) == _written(_old_lay_wall(line, family, 5))
