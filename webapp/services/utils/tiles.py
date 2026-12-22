"""Whole-map filters computed only where their answer is read.

A neighbourhood filter (a grey dilation, a distance out to a limit) costs
its footprint times every cell of the raster. Several pipeline steps ran one
over the whole map and then read it near a few features: the ground round the
bridges, the cells within reach of a house. On a 32 km map the raster is 268 M
cells and the features cover a fraction of a percent of it.

The helpers here run the same scipy call on the tiles that hold a wanted
cell, each with a halo as wide as the filter reaches, and leave the rest at
the filter's fill value. At a wanted cell the result is the whole-map call's,
bit for bit: the halo holds every input that cell's answer depends on.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

DEFAULT_TILE = 256


def tiles_holding(need: np.ndarray, tile: int = DEFAULT_TILE) -> Iterator[tuple[slice, slice]]:
    """The ``tile`` x ``tile`` blocks of ``need`` (a boolean raster) that hold
    a True, as ``(rows, cols)`` slices, in row-major order."""
    rows, cols = need.shape
    if not rows or not cols:
        return
    # One pass over the raster: any() per block, without a Python loop over
    # every block of a large map.
    pad_r, pad_c = (-rows) % tile, (-cols) % tile
    blocks = need
    if pad_r or pad_c:
        blocks = np.pad(need, ((0, pad_r), (0, pad_c)), constant_values=False)
    held = blocks.reshape(blocks.shape[0] // tile, tile, blocks.shape[1] // tile, tile).any(axis=(1, 3))
    for tr, tc in zip(*np.nonzero(held)):
        r0, c0 = int(tr) * tile, int(tc) * tile
        yield slice(r0, min(r0 + tile, rows)), slice(c0, min(c0 + tile, cols))


def grey_dilation_where(src: np.ndarray, structure: np.ndarray, need: np.ndarray,
                        cval: float = -np.inf, tile: int = DEFAULT_TILE) -> np.ndarray:
    """``ndimage.grey_dilation(src, structure=structure, mode="constant",
    cval=cval)`` at the cells of ``need``; ``cval`` in the tiles that hold
    none of them.

    ``structure`` has odd sides. A tile's halo is half the structure, so
    every input a cell of the tile reads is in the window; past the raster's
    edge the window ends and scipy fills with ``cval``, as it does for the
    whole raster.
    """
    from scipy import ndimage

    if src.shape != need.shape:
        raise ValueError(f"src {src.shape} and need {need.shape} differ")
    if structure.shape[0] % 2 != 1 or structure.shape[1] % 2 != 1:
        raise ValueError(f"structure sides must be odd, got {structure.shape}")
    halo_r, halo_c = structure.shape[0] // 2, structure.shape[1] // 2
    out = np.full(src.shape, cval, dtype=src.dtype)
    rows, cols = src.shape
    for rs, cs in tiles_holding(need, tile):
        r0, r1 = max(rs.start - halo_r, 0), min(rs.stop + halo_r, rows)
        c0, c1 = max(cs.start - halo_c, 0), min(cs.stop + halo_c, cols)
        window = ndimage.grey_dilation(
            src[r0:r1, c0:c1], structure=structure, mode="constant", cval=cval,
        )
        out[rs, cs] = window[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0]
    return out


EDT_TILE = 512


def edt_tiles(mask: np.ndarray, reach_px: float, consume, tile: int | None = None,
              workers: int | None = None, invert: bool = False, indices: bool = False) -> list:
    """``ndimage.distance_transform_edt(mask)`` handed out tile by tile
    (of ``~mask`` with ``invert``, without the whole-raster copy).

    ``consume(rows, cols, dist)`` is called once per tile, in worker threads,
    with that tile's distances (float64); its return values come back as a
    list in row-major order. ``dist`` is the whole-raster transform's value,
    to the last bit, wherever that value is below ``reach_px``; elsewhere it
    is at least ``reach_px`` (``inf`` when the tile's window holds no
    background at all). So a caller that clips at ``reach_px`` or below, or
    asks only "nearer than", gets the whole-raster answer.

    With ``indices`` it is ``consume(rows, cols, dist, ir, ic)``: the row and
    column, in the whole raster, of each cell's nearest background cell, as
    ``return_indices=True`` gives them, to be read only where ``dist`` is
    below ``reach_px``; both are None when the window holds no background.

    Why: a cell's nearest background within the reach lies within the reach,
    so a window of the tile plus that margin holds it, and scipy's transform
    is exact (the root of a whole number of cells). The whole-raster call is
    one thread and four whole-map float64 rasters of its own; the tiles run
    side by side (scipy releases the GIL) and no temporary is larger than a
    tile, which matters on a large map whose big arrays are files (#739).
    """
    from concurrent.futures import ThreadPoolExecutor

    from scipy import ndimage

    from services.utils.parallel import default_workers

    rows, cols = mask.shape
    if not rows or not cols:
        return []
    tile = int(tile or EDT_TILE)
    halo = int(np.ceil(reach_px)) + 1

    def one(box):
        rs, cs = box
        r0, r1 = max(rs.start - halo, 0), min(rs.stop + halo, rows)
        c0, c1 = max(cs.start - halo, 0), min(cs.stop + halo, cols)
        window = mask[r0:r1, c0:c1]
        if invert:
            window = np.logical_not(window)
        shape = (rs.stop - rs.start, cs.stop - cs.start)
        own = (slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0))
        if not window[own].any():
            # The tile is all background: every cell is its own nearest.
            dist = np.zeros(shape, dtype=np.float64)
            if not indices:
                return consume(rs, cs, dist)
            ir, ic = np.indices(shape, dtype=np.int32)
            return consume(rs, cs, dist, ir + rs.start, ic + cs.start)
        if window.all():
            dist = np.full(shape, np.inf, dtype=np.float64)
            return consume(rs, cs, dist, None, None) if indices else consume(rs, cs, dist)
        if not indices:
            return consume(rs, cs, ndimage.distance_transform_edt(window)[own])
        dist, (ir, ic) = ndimage.distance_transform_edt(window, return_indices=True)
        return consume(rs, cs, dist[own], ir[own] + r0, ic[own] + c0)

    if (not mask.any()) if invert else mask.all():
        # No background anywhere: scipy's answer for that is its own (the
        # distance to a point off the raster's corner). Keep it.
        whole = (slice(0, rows), slice(0, cols))
        full = np.logical_not(mask) if invert else mask
        if not indices:
            return [consume(*whole, ndimage.distance_transform_edt(full))]
        dist, (ir, ic) = ndimage.distance_transform_edt(full, return_indices=True)
        return [consume(*whole, dist, ir, ic)]
    boxes = [
        (slice(top, min(top + tile, rows)), slice(left, min(left + tile, cols)))
        for top in range(0, rows, tile) for left in range(0, cols, tile)
    ]
    count = max(1, min(workers or default_workers(), len(boxes)))
    if count == 1:
        return [one(box) for box in boxes]
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="edt-tile") as pool:
        return list(pool.map(one, boxes))


def edt_within(mask: np.ndarray, reach_px: float, scale: float = 1.0, dtype=np.float32,
               invert: bool = False) -> np.ndarray:
    """``(distance_transform_edt(mask) * scale).astype(dtype)`` wherever the
    distance is below ``reach_px`` cells; at least ``reach_px * scale``
    (possibly ``inf``) elsewhere. For a caller that only reads distances
    below a known reach: see ``edt_tiles``. ``invert``: of ``~mask``."""
    out = np.empty(mask.shape, dtype=dtype)

    def keep(rows, cols, dist):
        out[rows, cols] = dist * scale

    edt_tiles(mask, reach_px, keep, invert=invert)
    return out


def map_tiles(fn, halo: int, *arrays: np.ndarray, dtype, tile: int | None = None,
              workers: int | None = None) -> np.ndarray:
    """``fn(*arrays)`` worked out tile by tile, for a ``fn`` whose answer at
    a cell depends only on the cells within ``halo`` of it (a morphology of
    that many steps, a filter of that half-size).

    ``fn`` is given each array's window (the tile and ``halo`` cells round
    it, cut at the raster's edge) and returns that window's result; the
    tile's own cells of it are kept. The result is ``fn`` of the whole
    rasters, cell for cell, as long as ``fn`` treats what lies beyond a
    window as it treats what lies beyond the raster only at the raster's
    edge, which a window that is cut there shares with it. The tiles run
    side by side, and no temporary is larger than a window.
    """
    from concurrent.futures import ThreadPoolExecutor

    from services.utils.parallel import default_workers

    rows, cols = arrays[0].shape
    out = np.empty((rows, cols), dtype=dtype)
    halo = max(0, int(halo))
    tile = int(tile or EDT_TILE)

    def one(box):
        rs, cs = box
        r0, r1 = max(rs.start - halo, 0), min(rs.stop + halo, rows)
        c0, c1 = max(cs.start - halo, 0), min(cs.stop + halo, cols)
        part = fn(*(a[r0:r1, c0:c1] for a in arrays))
        out[rs, cs] = part[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0]

    boxes = [
        (slice(top, min(top + tile, rows)), slice(left, min(left + tile, cols)))
        for top in range(0, rows, tile) for left in range(0, cols, tile)
    ]
    count = max(1, min(workers or default_workers(), len(boxes)))
    if count == 1:
        for box in boxes:
            one(box)
    else:
        with ThreadPoolExecutor(max_workers=count, thread_name_prefix="map-tile") as pool:
            list(pool.map(one, boxes))
    return out


# A strip's temporaries stay under this: from 16 MiB a large map keeps an
# array in a file (services.big_alloc.THRESHOLD_BYTES), and a file made,
# filled and thrown away for every strip is a disk write for nothing.
STRIP_TEMP_BYTES = 12 * 1024 * 1024


def strip_rows(width: int, bytes_per_pixel: int, most_pixels: int | None = None) -> int:
    """Rows per strip of a raster ``width`` wide, for work whose largest
    temporary takes ``bytes_per_pixel``: as many as keep it under
    ``STRIP_TEMP_BYTES`` (and under ``most_pixels`` pixels), at least one."""
    pixels = STRIP_TEMP_BYTES // max(1, int(bytes_per_pixel))
    if most_pixels is not None:
        pixels = min(pixels, int(most_pixels))
    return max(1, pixels // max(1, int(width)))


def for_row_strips(rows: int, per_strip: int, fn, workers: int | None = None) -> list:
    """``fn(r0, r1)`` for every strip of ``per_strip`` rows, side by side;
    the return values in order. For work that is row by row on its own:
    each strip reads and writes its own rows only."""
    from concurrent.futures import ThreadPoolExecutor

    from services.utils.parallel import default_workers

    spans = [(r0, min(rows, r0 + per_strip)) for r0 in range(0, rows, max(1, per_strip))]
    count = max(1, min(workers or default_workers(), len(spans)))
    if count == 1:
        return [fn(r0, r1) for r0, r1 in spans]
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="row-strip") as pool:
        return list(pool.map(lambda span: fn(*span), spans))


def grey_dilation_at(source, shape: tuple[int, int], structure: np.ndarray,
                     rows: np.ndarray, cols: np.ndarray, cval: float = -np.inf,
                     tile: int = 64) -> np.ndarray:
    """``ndimage.grey_dilation(src, structure=structure, mode="constant",
    cval=cval)[rows, cols]``, for a ``src`` that is never made whole:
    ``source(rs, cs)`` returns ``src[rs, cs]`` (two slices), and is asked
    only for the windows round the wanted cells.

    The cells are taken a ``tile`` x ``tile`` block at a time; a block's
    window is the box of its own wanted cells and half the structure round
    it, so every input a wanted cell reads is in it, and past the raster's
    edge (``shape``) the window ends and scipy fills with ``cval`` as it
    does for the whole raster. The answer is the whole raster's, bit for
    bit (``grey_dilation_where`` rests on the same); the work is the wanted
    cells' neighbourhoods and not whole tiles, which is what the few cells
    round a bridge on a large map ask for.
    """
    from scipy import ndimage

    if structure.shape[0] % 2 != 1 or structure.shape[1] % 2 != 1:
        raise ValueError(f"structure sides must be odd, got {structure.shape}")
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.shape != cols.shape or rows.ndim != 1:
        raise ValueError(f"rows {rows.shape} and cols {cols.shape} must be two lists of one length")
    n_rows, n_cols = shape
    if not rows.size:
        return np.empty(0, dtype=source(slice(0, 0), slice(0, 0)).dtype)
    halo_r, halo_c = structure.shape[0] // 2, structure.shape[1] // 2
    tile = max(1, int(tile))
    block = (rows // tile) * (n_cols // tile + 1) + cols // tile
    order = np.argsort(block, kind="stable")
    cuts = np.flatnonzero(np.diff(block[order])) + 1
    out = None
    for group in np.split(order, cuts):
        r, c = rows[group], cols[group]
        r0, r1 = max(int(r.min()) - halo_r, 0), min(int(r.max()) + halo_r + 1, n_rows)
        c0, c1 = max(int(c.min()) - halo_c, 0), min(int(c.max()) + halo_c + 1, n_cols)
        window = ndimage.grey_dilation(
            source(slice(r0, r1), slice(c0, c1)), structure=structure, mode="constant", cval=cval,
        )
        if out is None:
            out = np.empty(rows.size, dtype=window.dtype)
        out[group] = window[r - r0, c - c0]
    return out


def true_cells(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero(mask)`` of a two-dimensional boolean raster: the rows and
    columns of its True cells, row by row, as ``np.nonzero`` gives them.
    NumPy walks a two-dimensional array an index pair at a time; along the
    flat array it skips the empty stretches (a map with a few roads on it is
    nearly all empty), and the pair is the flat index divided by the width."""
    mask = np.ascontiguousarray(mask)
    at = np.flatnonzero(mask)
    return np.divmod(at, mask.shape[1]) if at.size else (at, at.copy())


def minimum_filter_at(src: np.ndarray, size: int, rows: np.ndarray, cols: np.ndarray,
                      tile: int = 64) -> np.ndarray:
    """``ndimage.minimum_filter(src, size=size)[rows, cols]`` (scipy's
    default edge, ``reflect``), worked out round the wanted cells only.

    ``size`` is odd. The cells are taken a ``tile`` x ``tile`` block at a
    time; a block's window is the box of its own wanted cells and half the
    filter round it, cut at the raster's edge. A wanted cell's whole
    neighbourhood is in it, and where the neighbourhood reaches past the
    raster the window ends there too, so scipy mirrors the same cells as for
    the whole raster. A minimum has no arithmetic in it: the answer is the
    whole raster's value, bit for bit. For a filter read at the points along
    a few lines, of a map it would otherwise be run over whole.

    Not-a-number has no order: what scipy's running minimum gives near one
    depends on the cells it passed before, further back than the filter is
    wide. A raster holding any is therefore filtered whole, as before.
    """
    from scipy import ndimage

    size = int(size)
    if size < 1 or size % 2 != 1:
        raise ValueError(f"size must be odd, got {size}")
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.shape != cols.shape or rows.ndim != 1:
        raise ValueError(f"rows {rows.shape} and cols {cols.shape} must be two lists of one length")
    out = np.empty(rows.size, dtype=src.dtype)
    if not rows.size:
        return out
    if np.isnan(src.min()):
        return ndimage.minimum_filter(src, size=size)[rows, cols]
    n_rows, n_cols = src.shape
    halo = size // 2
    tile = max(1, int(tile))
    block = (rows // tile) * (n_cols // tile + 1) + cols // tile
    order = np.argsort(block, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(block[order])) + 1):
        r, c = rows[group], cols[group]
        r0, r1 = max(int(r.min()) - halo, 0), min(int(r.max()) + halo + 1, n_rows)
        c0, c1 = max(int(c.min()) - halo, 0), min(int(c.max()) + halo + 1, n_cols)
        window = ndimage.minimum_filter(src[r0:r1, c0:c1], size=size)
        out[group] = window[r - r0, c - c0]
    return out
