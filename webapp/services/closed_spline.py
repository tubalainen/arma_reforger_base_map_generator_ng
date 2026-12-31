"""
The curve Enfusion draws through a closed spline shape, and its repair (#555).

Workbench draws a ``SplineShapeEntity`` as a uniform Catmull-Rom curve
through its control points. The repeated closing point we write (last =
first) is a real control point: it adds a zero-length segment at the seam,
and the importer's model only matched the exported map with it kept
(Q-019, importer #39).

The in-game map export (``MapDataExporter.ExportRasterization`` with
generator areas) fills each forest from that curve. Where the curve crosses
itself, a large straight-edged wedge of forest can drop out of the map
raster, although the trees are in the world: rect143's ``Forest_Pine_NE_001``
lost 15.7 % of the map to one 279 m² zig-zag at control points 58-60.
Not every crossing breaks the raster and nobody can predict which one does,
so the rule is: no outline we write crosses itself, as drawn.

The polygon itself is already simple (``preserve_topology`` + the validity
repair); the crossings come from the curve's overshoot at sharp corners and
long edges. :func:`untangle_closed_ring` removes them, cheapest first:

1. drop a spike vertex whose triangle is tiny (the zig-zag the importer
   fixed by hand in their variant A);
2. otherwise add the midpoint of the segments involved: the polygon is
   unchanged, and the denser curve follows its edges more tightly;
3. otherwise move the seam (the ring's first point) to another vertex.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Samples per control segment. The fixer checks at the same fine step as
# the tests, so a crossing too small for a coarse sampling is still found.
DRAWN_SAMPLES = 64
DRAWN_SAMPLES_VERIFY = DRAWN_SAMPLES

# A vertex is dropped only when its triangle with its neighbours is at most
# this big: a zig-zag, not a corner of the wood. rect143's spike is 279 m².
SPIKE_MAX_AREA_M2 = 1500.0

# Bound on repair steps per ring.
MAX_REPAIR_STEPS = 60


def drawn_curve(points, samples: int = DRAWN_SAMPLES) -> np.ndarray:
    """The closed Catmull-Rom curve through *points* as Enfusion draws it.

    *points* are the control points exactly as written, closing duplicate
    included, as an (n, 2) sequence of x, z. Returns ``n * samples`` points;
    the curve closes from the last sample back to the first.
    """
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    idx = np.arange(n)
    p0 = p[(idx - 1) % n][:, None, :]
    p1 = p[idx][:, None, :]
    p2 = p[(idx + 1) % n][:, None, :]
    p3 = p[(idx + 2) % n][:, None, :]
    out = 0.5 * (
        2 * p1
        + (p2 - p0) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    )
    return out.reshape(-1, 2)


def curve_crossings(curve: np.ndarray) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of curve segments that properly cross.

    Segment i runs from ``curve[i]`` to ``curve[i + 1]`` (the last one back
    to ``curve[0]``). A touch at an end point is not a crossing: the seam's
    zero-length segment passes through the first point twice on every
    closed shape, and that draws fine.
    """
    import shapely

    a = curve
    b = np.roll(curve, -1, axis=0)
    m = len(curve)
    if m < 4:
        return []
    # A curve that never meets itself has no crossing: one test of the whole
    # line, which is what most rings are.
    if shapely.is_simple(shapely.linestrings(np.concatenate([a, a[:1]]))):
        return []
    segs = shapely.linestrings(np.stack([a, b], axis=1))
    tree = shapely.STRtree(segs)
    # The pairs whose boxes meet, then the crossing test on those alone. Asked
    # with the predicate, the index prepared every segment first: 44 s of a
    # 16 km export, nine tenths of it that.
    left, right = tree.query(segs)
    keep = (left < right) & (right - left != 1) & ~((left == 0) & (right == m - 1))
    left, right = left[keep], right[keep]
    hit = shapely.crosses(segs[left], segs[right])
    return sorted(set(zip(left[hit].tolist(), right[hit].tolist())))


def ring_crossings(ring, samples: int = DRAWN_SAMPLES) -> list[tuple[float, float]]:
    """Self-crossings of the curve drawn through *ring*.

    *ring* is the ring WITHOUT the closing point (as the generator holds it);
    the closing point is added here, as the writer adds it. Each crossing is
    given as the two control-segment positions (segment + fraction) that
    cross, in written point numbering.
    """
    pts = list(ring) + [ring[0]]
    pairs = curve_crossings(drawn_curve(pts, samples))
    return [(i / samples, j / samples) for i, j in pairs]


def _area(ring: np.ndarray) -> float:
    x, z = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def _valid(ring: np.ndarray) -> bool:
    import shapely

    return len(ring) >= 3 and bool(shapely.is_valid(shapely.Polygon(ring)))


def _count(ring: np.ndarray) -> int:
    return len(ring_crossings(ring.tolist()))


def untangle_closed_ring(
    ring: list[dict],
    max_pts: int,
    name: str = "",
    spike_max_area_m2: float = SPIKE_MAX_AREA_M2,
    quiet: bool = False,
) -> list[dict]:
    """Return *ring* changed so the curve drawn through it does not cross itself.

    *ring* is a list of ``{"x", "y", "z"}`` dicts in local metres without the
    closing point. A ring whose curve is clean comes back unchanged (the same
    list). A ring that cannot be cleared within :data:`MAX_REPAIR_STEPS` is
    logged as an error and returned with as few crossings as were reached;
    it is never dropped.

    ``spike_max_area_m2``: the largest triangle a vertex may span with its
    neighbours and still be dropped. A forest loses nothing that shows with
    a zig-zag of up to 1500 m2; a tarn's ring is its water (#903), so the lake writer
    passes a small one and its rings are repaired with added points instead.

    ``quiet``: log the outcome at debug level only, for a caller that tries
    several rings and reports the one it writes (#906).
    """
    if len(ring) < 3:
        return ring
    xz = np.array([(p["x"], p["z"]) for p in ring], dtype=np.float64)
    ys = [p["y"] for p in ring]
    if not ring_crossings(xz.tolist()):
        return ring

    start_count = _count(xz)
    for _ in range(MAX_REPAIR_STEPS):
        crossings = ring_crossings(xz.tolist())
        if not crossings:
            break
        step = _repair_step(xz, ys, crossings, max_pts, spike_max_area_m2)
        if step is None:
            break
        xz, ys = step

    left = _count(xz)
    if quiet:
        logger.debug(
            "Spline %s: %d of %d self-crossing(s) left (%d -> %d points).",
            name or "?", left, start_count, len(ring), len(xz),
        )
    elif left:
        logger.error(
            "Spline %s: %d of %d self-crossing(s) of its drawn curve could "
            "not be removed; the in-game map may miss forest there (#555).",
            name or "?", left, start_count,
        )
    else:
        logger.info(
            "Spline %s: removed %d self-crossing(s) of its drawn curve "
            "(%d -> %d points) (#555).",
            name or "?", start_count, len(ring), len(xz),
        )
    return [{"x": float(x), "y": float(y), "z": float(z)} for (x, z), y in zip(xz, ys)]


def _span(n: int, a: int, b: int) -> list[int]:
    """Control points from *a* to *b* (inclusive), the shorter way round a
    ring of *n* written points (closing point = index n - 1)."""
    fwd = (b - a) % n
    if fwd <= n - fwd:
        return [(a + k) % n for k in range(fwd + 1)]
    return [(b + k) % n for k in range(n - fwd + 1)]


def _repair_step(
    xz: np.ndarray, ys: list, crossings, max_pts: int,
    spike_max_area_m2: float = SPIKE_MAX_AREA_M2,
):
    """One repair of the first crossing; None when nothing helps."""
    n = len(xz)
    written = n + 1  # with the closing point
    before = len(crossings)
    si, sj = (int(c) for c in crossings[0])
    # Written index n is the closing point = ring index 0.
    involved = sorted({(k % written) % n for k in _span(written, si, sj + 1)})
    # Widen by one control point on each side: a crossing within one
    # segment is shaped by its neighbours' tangents.
    involved = sorted({(k + d) % n for k in involved for d in (-1, 0, 1)})
    area0 = _area(xz)

    # 1. Drop a spike.
    best = None
    if n > 3:
        for k in involved:
            tri = np.array([xz[k - 1], xz[k], xz[(k + 1) % n]])
            if _area(tri) > spike_max_area_m2:
                continue
            cand = np.delete(xz, k, axis=0)
            if not _valid(cand):
                continue
            c = _count(cand)
            if c >= before:
                continue
            key = (c, abs(_area(cand) - area0))
            if best is None or key < best[0]:
                best = (key, cand, ys[:k] + ys[k + 1:])
    if best is not None:
        return best[1], best[2]

    # 2. Densify: midpoints of the two crossing segments and their
    # neighbours. The polygon stays the same; the curve through more points
    # hugs its edges closer, so repeating this converges on the (simple)
    # polygon. A step may leave the count equal while it closes in.
    segs = set()
    for s in (si, sj):
        for d in (-1, 0, 1):
            w = (s + d) % written
            if w == n:  # the seam's zero-length segment: its neighbours
                segs.update({n - 1, 0})
            else:
                segs.add(w)
    if n + len(segs) <= max_pts:
        new_xz, new_ys = [], []
        for k in range(n):
            new_xz.append(xz[k])
            new_ys.append(ys[k])
            if k in segs:
                nxt = (k + 1) % n
                new_xz.append((xz[k] + xz[nxt]) / 2.0)
                new_ys.append((ys[k] + ys[nxt]) / 2.0)
        cand = np.array(new_xz)
        if _valid(cand) and _count(cand) <= before:
            return cand, new_ys

    # 3. Move the seam to the straightest vertex outside the crossing.
    best = None
    for k in range(1, n):
        if k in involved:
            continue
        a, b = xz[k - 1] - xz[k], xz[(k + 1) % n] - xz[k]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            continue
        straight = float(np.dot(a, b) / (na * nb))  # -1 = straight
        cand = np.roll(xz, -k, axis=0)
        c = _count(cand)
        if c >= before:
            continue
        key = (c, straight)
        if best is None or key < best[0]:
            best = (key, cand, ys[k:] + ys[:k])
    if best is not None:
        return best[1], best[2]
    return None


def ring_area_change(before: list[dict], after: list[dict]) -> float:
    """Signed change of the polygon area, m²."""
    a = np.array([(p["x"], p["z"]) for p in before])
    b = np.array([(p["x"], p["z"]) for p in after])
    return _area(b) - _area(a)


__all__ = [
    "DRAWN_SAMPLES",
    "DRAWN_SAMPLES_VERIFY",
    "SPIKE_MAX_AREA_M2",
    "drawn_curve",
    "curve_crossings",
    "ring_crossings",
    "untangle_closed_ring",
    "ring_area_change",
]
