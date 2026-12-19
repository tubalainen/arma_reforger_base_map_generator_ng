"""Stones on ditch banks (#544).

Sparse clusters of small and medium granite stones along the banks of the
ditches between crop fields (#488) and on the field side of the ditches
beside roads (#332) where a crop field lies beyond: what a farmer lifts off
the field and drops at its edge. Numbers and kinds: ``config.stones``
(``STONE_DITCH_BANK_*``).

Two parts, like the shrub lines (#480):

* ``bank_candidates``: pure geometry and numpy. Along each bank (a line, a
  side, how far from the line the bank starts and ends) clusters are drawn
  from the bank's own random stream, keyed by its geometry, so a stone
  depends only on its ditch and the map.
* ``ditch_bank_stones``: the project generator's side. It reads the ditches
  the heightmap step cut, the roads written, the crop fields, the pipes and
  entrances, and keeps a stone only where it lies on a bank: off every
  ditch's bottom, off every road's bed, off the pipe ends and the entrances,
  within the bank's own width, and (when the built heights are known) where
  the ground there rises from the bottom towards the top as a bank does.

The stones then join the others in ``stones.layer``: the clear ground drops
what lies on a road, a building or water, and the clusters are laid along
the ground (#529/#530).
"""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from config.stones import (
    STONE_CLASS_CODES,
    STONE_DITCH_BANK_CLASS,
    STONE_DITCH_BANK_CLUSTER_SIZES,
    STONE_DITCH_BANK_CLUSTERS_PER_100M,
    STONE_DITCH_BANK_KINDS,
    STONE_DITCH_BANK_MIN_DEPTH_M,
    STONE_DITCH_BANK_PAST_TOP_M,
    STONE_DITCH_BANK_RISE_SHARE,
    STONE_DITCH_BANK_SPREAD_M,
    STONE_PREFABS,
    STONE_TREE_CORE_SHARE,
    STONE_UPRIGHT_TILT_DEG,
)
from services.stones import Stones, empty_stones

logger = logging.getLogger(__name__)

BANK_CODE = STONE_CLASS_CODES[STONE_DITCH_BANK_CLASS]


@dataclass
class Bank:
    """One bank of one ditch. ``coords``: the line the ditch is laid out
    from (a field ditch's centre, a road's centre), terrain-local x, z.
    ``side``: +1 the left of the line's direction, -1 the right. The bank
    runs from ``lo_m`` (the bottom's edge) to ``hi_m`` (its top) from the
    line; the bottom's middle is ``bottom_m`` from it. ``field_probe_m``:
    when set, a crop field must lie that far from the line (a road ditch
    next to a field)."""
    coords: np.ndarray
    side: int
    lo_m: float
    hi_m: float
    bottom_m: float
    kind: str
    field_probe_m: Optional[float] = None
    # Clusters per 100 m of this bank; None: bank_candidates' own rate.
    per_100m: Optional[float] = None

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=np.float64).reshape(-1, 2)

    @property
    def length_m(self) -> float:
        seg = np.diff(self.coords, axis=0)
        return float(np.hypot(seg[:, 0], seg[:, 1]).sum()) if len(seg) else 0.0

    def seed_key(self) -> list[int]:
        """The bank's own random stream: its geometry, side and kind."""
        a, b = self.coords[0], self.coords[-1]
        text = f"{self.kind}|{self.side}|{a[0]:.1f},{a[1]:.1f}|{b[0]:.1f},{b[1]:.1f}|{len(self.coords)}"
        return [zlib.crc32(text.encode("utf-8"))]


@dataclass
class Candidates:
    """The stones drawn along the banks, with, per stone, where on its bank
    it was drawn: the station on the line (``px``, ``pz``), the unit normal
    towards its side (``nx``, ``nz``), its offset from the line, its bank's
    ``lo_m``/``hi_m``/``bottom_m`` and ``field_probe_m`` (NaN: none)."""
    stones: Stones
    px: np.ndarray
    pz: np.ndarray
    nx: np.ndarray
    nz: np.ndarray
    offset: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    bottom: np.ndarray
    field_probe: np.ndarray
    road: np.ndarray        # bool: a road ditch's bank
    stream: np.ndarray      # bool: a stream's bank (#620)

    def take(self, keep: np.ndarray) -> "Candidates":
        return Candidates(self.stones.take(keep), *(getattr(self, f)[keep] for f in _META))

    def __len__(self) -> int:
        return len(self.stones)


_META = ("px", "pz", "nx", "nz", "offset", "lo", "hi", "bottom", "field_probe", "road",
         "stream")


def _stations(coords: np.ndarray, along: np.ndarray):
    """Points and unit left normals at distances ``along`` the polyline."""
    seg = np.diff(coords, axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    i = np.clip(np.searchsorted(cum, along, side="right") - 1, 0, len(seg) - 1)
    ln_safe = np.where(ln > 0, ln, 1.0)
    u = seg / ln_safe[:, None]
    t = (along - cum[i])[:, None]
    p = coords[i] + u[i] * t
    n = np.column_stack([-u[i, 1], u[i, 0]])
    return p, n


def _empty() -> Candidates:
    z = np.zeros(0)
    return Candidates(empty_stones(), z, z, z, z, z, z, z, z, z, np.zeros(0, dtype=bool),
                      np.zeros(0, dtype=bool))


def bank_candidates(banks: Sequence[Bank], seed: int,
                    clusters_per_100m: float = STONE_DITCH_BANK_CLUSTERS_PER_100M) -> Candidates:
    """Clusters of stones along each bank: their number a Poisson draw of
    ``clusters_per_100m`` per 100 m, each of STONE_DITCH_BANK_CLUSTER_SIZES
    stones within STONE_DITCH_BANK_SPREAD_M of its centre along the bank,
    each stone across the bank from the bottom's edge plus its core to
    STONE_DITCH_BANK_PAST_TOP_M past the top. Single stones are turned
    every way; a cluster prefab upright (``follow_ground`` lays it along the
    bank later)."""
    sizes = np.asarray(STONE_DITCH_BANK_CLUSTER_SIZES, dtype=np.float64)
    p_size = sizes / sizes.sum()
    kinds = STONE_DITCH_BANK_KINDS
    w = np.array([k.weight for k in kinds], dtype=np.float64)
    w /= w.sum()
    out: dict[str, list] = {f: [] for f in ("prefab", "x", "z", "pitch", "yaw", "roll", "scale",
                                            *_META)}
    for bank in banks:
        length = bank.length_m
        if length <= 0 or bank.hi_m <= bank.lo_m or len(bank.coords) < 2:
            continue
        rng = np.random.default_rng([seed & 0xFFFFFFFF, *bank.seed_key()])
        rate = clusters_per_100m if bank.per_100m is None else bank.per_100m
        n_clusters = int(rng.poisson(rate * length / 100.0))
        if n_clusters <= 0:
            continue
        centres = rng.uniform(0.0, length, n_clusters)
        counts = rng.choice(len(sizes), size=n_clusters, p=p_size) + 1
        along = np.repeat(centres, counts) + rng.uniform(
            -STONE_DITCH_BANK_SPREAD_M, STONE_DITCH_BANK_SPREAD_M, int(counts.sum()))
        n = along.size
        kind = rng.choice(len(kinds), size=n, p=w)
        scale = rng.uniform([kinds[k].scale_min for k in kind], [kinds[k].scale_max for k in kind])
        across = rng.uniform(0.0, 1.0, n)
        yaw = rng.uniform(-180.0, 180.0, n)
        free_pitch = rng.uniform(-90.0, 90.0, n)
        free_roll = rng.uniform(-180.0, 180.0, n)
        lean_p = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG, n)
        lean_r = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG, n)
        inside = (along >= 0.0) & (along <= length)
        if not inside.any():
            continue
        p, nrm = _stations(bank.coords, np.clip(along, 0.0, length))
        nrm = nrm * bank.side
        names = np.array([kinds[k].prefab for k in kind], dtype=object)
        radius = np.array([STONE_PREFABS[s].radius_m for s in names]) * scale
        core = STONE_TREE_CORE_SHARE * radius
        lo = bank.lo_m + core
        hi = bank.hi_m + STONE_DITCH_BANK_PAST_TOP_M
        inside &= lo < hi
        offset = lo + across * np.maximum(hi - lo, 0.0)
        upright = np.array([STONE_PREFABS[s].upright for s in names], dtype=bool)
        sel = inside
        k = int(sel.sum())
        if not k:
            continue
        out["prefab"].append(names[sel])
        out["x"].append(p[sel, 0] + nrm[sel, 0] * offset[sel])
        out["z"].append(p[sel, 1] + nrm[sel, 1] * offset[sel])
        out["pitch"].append(np.where(upright, lean_p, free_pitch)[sel])
        out["yaw"].append(yaw[sel])
        out["roll"].append(np.where(upright, lean_r, free_roll)[sel])
        out["scale"].append(scale[sel])
        out["px"].append(p[sel, 0])
        out["pz"].append(p[sel, 1])
        out["nx"].append(nrm[sel, 0])
        out["nz"].append(nrm[sel, 1])
        out["offset"].append(offset[sel])
        out["lo"].append(np.full(k, bank.lo_m))
        out["hi"].append(np.full(k, bank.hi_m))
        out["bottom"].append(np.full(k, bank.bottom_m))
        out["field_probe"].append(np.full(k, np.nan if bank.field_probe_m is None
                                          else bank.field_probe_m))
        out["road"].append(np.full(k, bank.kind == "road", dtype=bool))
        out["stream"].append(np.full(k, bank.kind == "stream", dtype=bool))
    if not out["x"]:
        return _empty()
    cat = {f: np.concatenate(v) for f, v in out.items()}
    n = cat["x"].size
    stones = Stones(cat["prefab"], np.full(n, BANK_CODE, dtype=np.uint8), cat["x"], np.zeros(n),
                    cat["z"], cat["pitch"], cat["yaw"], cat["roll"], cat["scale"])
    return Candidates(stones, *(cat[f] for f in _META))


def core_radius(stones: Stones) -> np.ndarray:
    return STONE_TREE_CORE_SHARE * stones.radius()


def clear_of(c: Candidates, shapes: Sequence, reach: Optional[np.ndarray] = None) -> np.ndarray:
    """True for each stone whose core (or ``reach``) touches none of
    ``shapes`` (shapely geometries, local metres)."""
    import shapely
    from shapely.strtree import STRtree

    keep = np.ones(len(c), dtype=bool)
    live = [g for g in shapes if g is not None and not g.is_empty]
    if not live or not keep.size:
        return keep
    if reach is None:
        reach = core_radius(c.stones)
    hit, _ = STRtree(live).query(shapely.points(c.stones.x, c.stones.z),
                                 predicate="dwithin", distance=reach)
    keep[np.unique(hit)] = False
    return keep


def rises_like_a_bank(c: Candidates, heights) -> np.ndarray:
    """True where the built ground at the stone lies part of the way up
    from its ditch's bottom (``bottom`` from the line, at its station) to
    the ground just past the bank's top: STONE_DITCH_BANK_RISE_SHARE of the
    rise, on a ditch at least STONE_DITCH_BANK_MIN_DEPTH_M deep. Where a bed
    or an entrance filled the ditch, or none was cut, there is no rise."""
    if heights is None or not len(c):
        return np.ones(len(c), dtype=bool)
    lo, hi = STONE_DITCH_BANK_RISE_SHARE
    h = heights.at(c.stones.x, c.stones.z)
    hb = heights.at(c.px + c.nx * c.bottom, c.pz + c.nz * c.bottom)
    top = c.hi + 1.0
    ht = heights.at(c.px + c.nx * top, c.pz + c.nz * top)
    depth = ht - hb
    with np.errstate(invalid="ignore", divide="ignore"):
        share = (h - hb) / depth
        ok = (depth >= STONE_DITCH_BANK_MIN_DEPTH_M) & (share >= lo) & (share <= hi)
    return np.where(np.isfinite(share), ok, False)


def field_beyond(c: Candidates, crops) -> np.ndarray:
    """True for the stones whose bank needs no field, and for those whose
    station has a crop field ``field_probe`` from the line (prepared
    shapely geometry ``crops``; none: no stone that needs one)."""
    import shapely

    need = np.isfinite(c.field_probe)
    keep = ~need
    if not need.any() or crops is None or crops.is_empty:
        return keep
    i = np.flatnonzero(need)
    x = c.px[i] + c.nx[i] * c.field_probe[i]
    z = c.pz[i] + c.nz[i] * c.field_probe[i]
    keep[i] = shapely.contains_xy(crops, x, z)
    return keep


def thin_to(c: Candidates, room: int, seed: int) -> Candidates:
    """At most ``room`` stones, dropped in a seeded random order."""
    room = max(0, int(room))
    if len(c) <= room:
        return c
    order = np.random.default_rng([seed & 0xFFFFFFFF, BANK_CODE, 7]).permutation(len(c))
    keep = np.zeros(len(c), dtype=bool)
    keep[order[:room]] = True
    return c.take(keep)


def bank_seed(map_name: str) -> int:
    return zlib.crc32(f"ditch_bank_stones|{map_name}".encode("utf-8"))


# --- The project generator's side --------------------------------------------

def field_ditch_banks(lines: Sequence) -> list[Bank]:
    """Both banks of each ditch between fields (#488): the road ditch's
    profile (#332) about its centre line."""
    from config.roads import ROAD_DITCH_BOTTOM_M, ROAD_DITCH_OUTER_M
    from config.stones import STONE_FIELD_BANK_CLUSTERS_PER_100M

    lo = ROAD_DITCH_BOTTOM_M / 2.0
    hi = lo + ROAD_DITCH_OUTER_M
    out = []
    for line in lines or ():
        for part in getattr(line, "geoms", [line]):
            coords = np.asarray(part.coords, dtype=np.float64)[:, :2]
            if len(coords) >= 2:
                for side in (1, -1):
                    out.append(Bank(coords, side, lo, hi, 0.0, "field",
                                    per_100m=STONE_FIELD_BANK_CLUSTERS_PER_100M))
    return out


def stream_banks(stretches: Sequence) -> list[Bank]:
    """Both sides of every stream's water (#620, ``river_water.RiverStretch``
    with a width per point): the shallows and the water's edge. Where the
    stream is a dug watercourse between fields (#621) at the field banks'
    rate."""
    from config.stones import (
        STONE_FIELD_BANK_CLUSTERS_PER_100M,
        STONE_STREAM_BANK_CLUSTERS_PER_100M,
        STONE_STREAM_BANK_IN_WATER_M,
        STONE_STREAM_BANK_PAST_EDGE_M,
        STONE_STREAM_BANK_PIECE_POINTS,
    )

    out = []
    step = max(2, int(STONE_STREAM_BANK_PIECE_POINTS))
    for st in stretches or ():
        if st.water_type != "stream" or not st.widths or len(st.points) < 2:
            continue
        xz = np.array([(p[0], p[2]) for p in st.points], dtype=np.float64)
        widths = np.asarray(st.widths, dtype=np.float64)
        in_field = np.asarray(st.in_field if st.in_field else np.zeros(len(xz)), dtype=bool)
        for a in range(0, len(xz) - 1, step - 1):
            b = min(len(xz), a + step)
            half = float(np.median(widths[a:b])) / 2.0
            lo = max(0.3, half - STONE_STREAM_BANK_IN_WATER_M)
            hi = half + STONE_STREAM_BANK_PAST_EDGE_M
            if hi <= lo or half < 1.0:          # a tapered end
                continue
            rate = (STONE_FIELD_BANK_CLUSTERS_PER_100M if in_field[a:b].mean() > 0.5
                    else STONE_STREAM_BANK_CLUSTERS_PER_100M)
            for side in (1, -1):
                out.append(Bank(xz[a:b], side, lo, hi, 0.0, "stream", per_100m=rate))
    return out


def road_half_width(road: dict) -> float:
    return max(float(road.get("width_m") or 4.0), float(road.get("built_width_m") or 0.0)) / 2.0


def road_ditch_banks(roads_written: Sequence, ditches) -> list[Bank]:
    """The outer bank of each road's ditch, both sides, where the ditch is
    in the mask at the road's ends or middle (it is checked per stone
    later). A crop field must lie past its top."""
    from config.roads import (
        ROAD_BED_MARGIN_M, ROAD_DITCH_BOTTOM_M, ROAD_DITCH_INNER_M, ROAD_DITCH_OUTER_M,
    )
    from config.stones import STONE_DITCH_BANK_FIELD_PROBE_M

    out = []
    if ditches is None:
        return out
    for road, points in roads_written or ():
        if road.get("is_bridge") or road.get("is_tunnel") or road.get("paint_only"):
            continue
        coords = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(coords) < 2:
            continue
        edge = road_half_width(road) + ROAD_BED_MARGIN_M
        bottom = edge + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M / 2.0
        lo = edge + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M
        hi = lo + ROAD_DITCH_OUTER_M
        for side in (1, -1):
            out.append(Bank(coords, side, lo, hi, bottom, "road",
                            field_probe_m=hi + STONE_DITCH_BANK_FIELD_PROBE_M))
    return out


def ditch_bank_stones(gen, room: int) -> tuple[Stones, dict]:
    """The stones on the ditch banks of ``gen`` (an EnfusionProjectGenerator
    after its roads and culverts are written), at most ``room``. Returns
    ``(stones, stats)``."""
    import shapely
    from shapely.geometry import LineString, Point

    from config.roads import ROAD_BED_MARGIN_M, ROAD_DITCH_BOTTOM_M
    from config.stones import (
        STONE_DITCH_BANK_CULVERT_CLEAR_M, STONE_DITCH_BANK_MAX_SHARE, STONE_MAX_OBJECTS,
    )
    from services.forest_planter import GroundMask
    from services.shrub_line_planting import ENTRANCE_GAP_HALF_M, ENTRANCE_GAP_REACH_M

    stats: dict = {}
    field_lines = list(getattr(gen, "field_ditch_lines", None) or [])
    ditch = gen._terrain_mask(getattr(gen, "ditch_mask", None), "Ditch")
    field_cut = gen._terrain_mask(getattr(gen, "field_ditch_mask", None), "Field-ditch")
    road_cut = None
    if ditch is not None and ditch.any():
        road_cut = ditch & ~field_cut if field_cut is not None else ditch
        if not road_cut.any():
            road_cut = None
    crops_list = [c for c in gen._crop_fields_local() if c is not None and not c.is_empty]
    crops = shapely.union_all(crops_list) if crops_list else None
    if crops is not None:
        shapely.prepare(crops)
    written = list(getattr(gen, "_road_lines_written", None) or [])
    banks = field_ditch_banks(field_lines)
    if crops is not None and road_cut is not None:
        banks += road_ditch_banks(written, road_cut)
    banks += stream_banks(getattr(gen, "river_stretches", None))
    stats["banks"] = len(banks)
    if not banks:
        return empty_stones(), stats
    c = bank_candidates(banks, bank_seed(gen.map_name))
    stats["drawn"] = len(c)

    def keep(mask, why):
        nonlocal c
        stats[why] = int((~mask).sum())
        c = c.take(mask)

    # A field ditch's own cut: where a road bed filled it, it is gone.
    if field_cut is not None and len(c):
        fm = GroundMask(field_cut, gen.cell_size)
        on = ~c.road & fm.touches(c.px + c.nx * c.bottom, c.pz + c.nz * c.bottom)
        keep(c.road | c.stream | on, "no_field_ditch_cut")
    # A road ditch: its bottom must be in the road-ditch cut at the station.
    if road_cut is not None and len(c):
        rm = GroundMask(road_cut, gen.cell_size)
        on = c.road & rm.on(c.px + c.nx * c.bottom, c.pz + c.nz * c.bottom)
        keep(~c.road | on, "no_road_ditch_cut")
    if len(c):
        keep(field_beyond(c, crops), "no_field_beyond")
    # Off every field ditch's bottom (its own and a neighbour's at a joint).
    bottoms = [ln.buffer(ROAD_DITCH_BOTTOM_M / 2.0, cap_style="flat") for ln in field_lines]
    # Off every road's bed (half width and its level margin).
    beds = []
    for road, points in written:
        if road.get("is_tunnel") or len(points) < 2:
            continue
        beds.append(LineString(points).buffer(road_half_width(road) + ROAD_BED_MARGIN_M))
    if len(c):
        keep(clear_of(c, bottoms + beds), "on_bottom_or_bed")
    # Off the pipe ends and out of the entrances across a road ditch.
    spots = [Point(x, z).buffer(STONE_DITCH_BANK_CULVERT_CLEAR_M)
             for x, z in getattr(gen, "_culvert_xz", None) or []]
    for e in getattr(gen, "ditch_entrances", None) or []:
        try:
            ax, az = e["along"]
            side = e["side"]
            nx, nz = -az * side, ax * side
            x, z = float(e["x"]), float(e["z"])
            reach = float(e.get("bottom_m") or 0.0) + ENTRANCE_GAP_REACH_M
            spots.append(LineString([(x, z), (x + nx * reach, z + nz * reach)])
                         .buffer(ENTRANCE_GAP_HALF_M, cap_style="flat"))
        except Exception:  # noqa: BLE001 - one odd record must not cost the rest
            continue
    if len(c) and spots:
        keep(clear_of(c, spots, reach=c.stones.radius()), "at_pipe_or_entrance")
    # The built ground: a bank rises from the bottom to the top.
    heights = None
    try:
        heights, _ = gen._built_ground()
    except Exception:  # noqa: BLE001 - without heights, the geometry alone
        logger.warning("Ditch-bank stones: built heights unknown", exc_info=True)
    stats["heights_checked"] = heights is not None
    if len(c):
        keep(rises_like_a_bank(c, heights), "not_on_a_bank")
    cap = int(min(room, STONE_DITCH_BANK_MAX_SHARE * STONE_MAX_OBJECTS))
    stats["thinned"] = max(0, len(c) - cap)
    c = thin_to(c, cap, bank_seed(gen.map_name))
    # Laid; space_out and the clear ground may still drop a few (stone_counts).
    stats["laid_field_ditch"] = int((~c.road & ~c.stream).sum())
    stats["laid_road_ditch"] = int(c.road.sum())
    stats["laid_stream_bank"] = int(c.stream.sum())
    if c.stream.any():
        # A stream's stones lie at its water and in it: they are told from
        # the water as the shore's stones are (drop_on_clear_ground), where
        # a ditch bank's stones keep off it.
        c.stones.cls[c.stream] = STONE_CLASS_CODES["shore"]
    return c.stones, stats
