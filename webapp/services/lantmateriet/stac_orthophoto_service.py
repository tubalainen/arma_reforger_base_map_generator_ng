"""
Lantmäteriet STAC Bild (orthophoto) service.

Fetches the most recent aerial orthophoto for Swedish terrain from the
Lantmäteriet STAC Bild API. Replaces the legacy WMS historical orthophoto
service (imagery dated 2005) with near-current imagery (2007–2025, 0.16 m/px).

Architecture notes:
- STAC catalog (api.lantmateriet.se/stac-bild/v1/) is OPEN — no auth for search.
- Asset downloads (dl1.lantmateriet.se) require HTTP Basic Auth (same credentials
  as the STAC Höjd elevation service).
- Tiles are ~2500 m × 2500 m COG GeoTIFF in EPSG:3006, RGBI (4 bands), ~460 MB each.
- Full tile downloads are impractical. Instead, GDAL VSICURL is used to open COG
  files directly over HTTPS; rasterio.merge() with a bounds constraint issues HTTP
  range requests for only the pixels we need (~2–5 MB per tile for a 5 km area).

Workflow:
1. POST /stac-bild/v1/search (open, no auth) — newest items first
2. Build VSICURL paths for the "data" asset of each matching item
3. Open all COGs in parallel via rasterio.Env(GDAL_HTTP_AUTH=BASIC, …) +
   /vsicurl/ prefix (ThreadPoolExecutor, capped at 8 workers — small
   round-trips, server tolerates the burst)
4. Read each tile's windowed intersection with the target bbox in two
   phases (RGB bands only — drops NIR band 4 — using COG overviews):
   Phase 1 = 4 parallel workers, single attempt per tile, failures
   deferred to Phase 2. Phase 2 = single-threaded serial retry sweep
   with jittered backoff (1–5s) so retries can't stampede or collide
   with still-running Phase 1 reads. Both phases share a daemon
   watchdog thread that emits heartbeat progress, flags stalled tiles
   (>60s in flight), and enforces a 10-min total wall-clock cap.
   Then first-wins merge in newest-first order so newer imagery takes
   priority. v1.5.6 + refs #118 — replaces the v1.5.5 in-worker retry
   loop that caused thrashing under dl1.lantmateriet.se's connection
   drops.
   If true-colour imagery covers only part of the area (a lake, the sea,
   the border) and no tile failed, the gaps are filled from a lower-
   resolution base warped onto the same grid — see MIN_FILL_COVERAGE.
5. Warp merged EPSG:3006 result to WGS84 at the requested pixel dimensions
   (single multi-band reproject with GDAL num_threads, all 3 bands at once)
6. Return PNG bytes — same format as the WMS service, so the existing
   reprojection step (step 7b in map_generator) aligns it correctly
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import io
import logging
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Optional

import httpx
import numpy as np

# Imported as a module, with the attribute read at call time. A
# `from ... import LANTMATERIET_CONFIG` binds the object that existed when this
# module was first imported, so a reassignment of
# `config.lantmateriet.LANTMATERIET_CONFIG` - the only way the config is ever
# reloaded - would never be seen here. See config/lantmateriet.py.
from config import lantmateriet as lm_config

logger = logging.getLogger(__name__)


def _default_workers() -> int:
    """Worker count for parallel tile I/O — matches services.utils.parallel."""
    return min(8, os.cpu_count() or 2)


def _default_read_workers() -> int:
    """Worker count for Phase 1 (parallel single-attempt) tile reads.

    Capped at 4 because dl1.lantmateriet.se drops connections under
    sustained range-read load — v1.5.5 at 6 workers still triggered
    ~30% per-attempt failure rates. Phase 2 picks up any failures
    serially, so we trade peak throughput for predictable success.
    """
    return min(4, os.cpu_count() or 2)


# Maximum fraction of the merged mosaic that may be nodata (all three bands
# exactly 0) before the orthophoto is rejected and the caller falls back.
#
# Counting *failed tiles* is not a proxy for coverage, which is how a 7% black
# corner shipped in SE_59N_14E: two tiles out of many failed, comfortably under
# the one-third tile budget, but they were edge tiles with no overlapping older
# tile to fill them in, so "newer-first overlap usually fills them in" did not
# hold. Measure the hole, not the attempts.
#
# 0.5% is generous. Measured on a real Lantmäteriet orthophoto, the natural
# rate of all-three-bands-zero pixels is *exactly zero* — even deep lake water
# bottoms out at (0, 16, 12), never (0, 0, 0) — so pure black is an unambiguous
# nodata signal. 0.5% of a 6617x8192 image is still a ~520 px block, roughly a
# 430 m square of solid black in game: visible, and worth losing orthophoto
# resolution to avoid.
MAX_NODATA_FRACTION = 0.005

# Filling a catalogue gap from a lower-resolution base instead of dropping
# the whole mosaic. On the Jönköping map true-colour STAC covers 75.1% of the
# box and the rest is Vättern; rejecting it shipped the entire map at 10 m
# because of a lake.
#
# The fill is used only when the hole is a *catalogue* gap — no tile failed to
# download. A failed download leaves a hole on land wherever that tile was, and
# filling it would bake a transient error into the map as a 10 m patch; the
# whole-map fallback, as before, makes that visible and worth a re-run.
#
# And only when STAC covers at least half the mosaic. Below that the map is
# mostly base imagery anyway, so one uniform source is the less surprising
# result than a high-resolution island with a seam round it.
#
# The seam runs along STAC tile edges, where 0.16 m imagery meets 10 m
# Sentinel-2, and is not feathered. On Jönköping it lies on open water, and
# STAC's own tiles of different epochs already meet in hard colour blocks on
# the same lake (checked on the live output, 2026-12-05), so the fill adds one
# more such edge — the cheap side of the trade against losing 0.16 m imagery
# on all the land. A map crossing the national border (>= half in Sweden)
# does get a hard 0.16 m / 10 m seam on land along it.
MIN_FILL_COVERAGE = 0.5

# The base is 10 m data (Sentinel-2) or the 2005 colour layer, filling water.
# Fetching it at the mosaic's full size (up to 16384 px) would cost a dozen
# EOX tiles for nothing; 2048 px over a 10 km map is ~5 m/px, already finer
# than Sentinel-2 itself. The warp onto the mosaic grid upsamples it.
FILL_BASE_MAX_DIM = 2048

# The base is warped onto the mosaic grid in horizontal strips of this many
# rows, so the working set stays ~100 MB even for a 16384 px mosaic instead of
# a second full-size copy.
FILL_STRIP_ROWS = 2048

# How far past the box edge a mosaic hole still counts (see bbox_footprint).
FOOTPRINT_PAD_PX = 4


# Page size for the STAC search, and the hard ceiling on how many pages we
# will walk. The catalogue holds every epoch ever flown, so an unbounded walk
# would pull hundreds of items for a large map.
STAC_SEARCH_PAGE_SIZE = 50
STAC_SEARCH_MAX_PAGES = 8

# Resolution of the coverage grid used to pick tiles. 700x700 over a ~6 km box
# is ~9 m per cell — far finer than a tile (2.5 km), so a tile can never be
# judged redundant because the grid was too coarse to see its contribution.
COVERAGE_GRID = 700

# STAC Bild's ``properties.spektraltyp`` says what an item's bands hold, and
# only true colour is usable: "rgbi" (R, G, B, NIR — the merge drops NIR) and
# "rgb". The same search also returns:
#   "pan" — single-band panchromatic (the historical se1g / se0_5g sets). The
#           merge has to skip these, so counting them as coverage leaves a
#           hole where they were the only tile picked.
#   "cir" — colour-infrared. Three bands whose headers are tagged red/green/
#           blue, but they hold NIR/R/G, so vegetation comes out red. Nothing
#           in the file tells it from true colour; only this property does.
# Measured on the Jönköping map (2026-12-05): 201 items, all four types, and
# the coverage pass picked 4 pan + 2 cir tiles among its 16.
TRUE_COLOUR_SPECTRAL_TYPES = frozenset({"rgb", "rgbi"})

_SPECTRAL_TYPE_NAMES = {"pan": "panchromatic (1-band)", "cir": "colour-infrared"}


def filter_true_colour_items(features: list) -> tuple[list, dict]:
    """Drop items whose ``spektraltyp`` is known and is not true colour.

    Runs *before* coverage selection, so coverage is measured over tiles the
    merge can actually use and older true-colour tiles get the chance to fill
    the ground a newer unusable one would have claimed.

    An item with no ``spektraltyp`` is kept: the band-count check when the COG
    is opened still catches a 1-band one.

    Returns ``(kept, {spektraltyp: excluded_count})``.
    """
    kept = []
    excluded: dict[str, int] = {}
    for feat in features:
        kind = (feat.get("properties") or {}).get("spektraltyp")
        if kind is None or str(kind).lower() in TRUE_COLOUR_SPECTRAL_TYPES:
            kept.append(feat)
        else:
            key = str(kind).lower()
            excluded[key] = excluded.get(key, 0) + 1
    return kept, excluded


def describe_excluded(excluded: dict) -> str:
    """``{"pan": 4, "cir": 2}`` → ``"2 colour-infrared, 4 panchromatic (1-band)"``."""
    return ", ".join(
        f"{n} {_SPECTRAL_TYPE_NAMES.get(kind, kind)}"
        for kind, n in sorted(excluded.items())
    )


def _search_page(client, url, body):
    """One STAC search POST. Returns (features, next_body_or_None)."""
    return client.post(url, json=body, headers=_SEARCH_HEADERS)


def _next_search_body(response_json):
    """Extract the POST body of the STAC ``next`` link, if the page has one.

    STAC API paginates with a ``rel: "next"`` link that carries the body for
    the follow-up POST. Lantmäteriet's catalogue does supply it; without
    following it the search silently returns only the newest page.
    """
    for link in response_json.get("links", []) or []:
        if link.get("rel") == "next" and link.get("body"):
            return link["body"]
    return None


def select_covering_items(features: list, bbox, grid: int = COVERAGE_GRID):
    """Pick the fewest newest-first items that cover ``bbox``.

    The catalogue is sorted newest-first, so walking it in order and keeping
    only items that contribute *new* ground gives the most recent imagery
    available at every point, with no redundant downloads.

    This exists because taking a fixed number of newest items does not cover
    the map. Tiles are ordered by acquisition time, not position: on the
    Hammarö map the first 50 of 151 items left the whole south-east corner
    unrequested, so the mosaic shipped 6.8% solid black with *zero* download
    failures (issue found 2026-09-12). Coverage is a property of which ground
    the tiles occupy — it cannot be bought with a bigger fixed limit.

    Returns ``(kept, covered_fraction)``.
    """
    import numpy as np

    w, s, e, n = bbox
    if e <= w or n <= s:
        return list(features), 0.0

    xs = np.linspace(w, e, grid)
    ys = np.linspace(s, n, grid)
    X, Y = np.meshgrid(xs, ys)
    covered = np.zeros(X.shape, dtype=bool)

    kept = []
    for feat in features:
        fb = feat.get("bbox")
        if not fb or len(fb) < 4:
            # No footprint to reason about — keep it rather than risk a hole.
            kept.append(feat)
            continue
        hit = (X >= fb[0]) & (X <= fb[2]) & (Y >= fb[1]) & (Y <= fb[3])
        if (hit & ~covered).any():
            kept.append(feat)
            covered |= hit
        if covered.all():
            break

    return kept, float(covered.mean())


def nodata_fraction(merged, within=None) -> float:
    """Fraction of an ``(bands, H, W)`` uint8 mosaic that is pure nodata.

    ``within``: optional ``(H, W)`` bool mask; count only those pixels.
    """
    import numpy as np

    if merged is None or merged.size == 0:
        return 1.0
    holes = np.all(merged == 0, axis=0)
    if within is not None and within.any():
        return float(holes[within].mean())
    return float(holes.mean())


def bbox_footprint(shape_hw, transform, bbox_wgs84) -> "np.ndarray":
    """``(H, W)`` bool mask of the mosaic pixels the warp to the WGS84 box
    reads: those inside the box, grown by ``FOOTPRINT_PAD_PX`` because the
    Lanczos kernel reaches 3 source pixels past the box edge (a hole just
    outside it came out as a pure-black edge pixel without the pad).

    The mosaic covers the EPSG:3006 *envelope* of the box, and the box is a
    trapezoid inside it, so the envelope's corners are never shown. Measured
    on Karlstad (2026-12-05): 0.24% of the mosaic was nodata, all of it in
    those corners — the output had no pure-black pixel — yet counting it cost
    a 5 s base fetch that changed nothing.
    """
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping, shape

    w, s, e, n = bbox_wgs84
    k = 32  # points per edge, so the projected edges bend as they should
    ring = (
        [(w + (e - w) * i / k, s) for i in range(k)]
        + [(e, s + (n - s) * i / k) for i in range(k)]
        + [(e - (e - w) * i / k, n) for i in range(k)]
        + [(w, n - (n - s) * i / k) for i in range(k)]
        + [(w, s)]
    )
    geom = transform_geom(
        "EPSG:4326", "EPSG:3006", {"type": "Polygon", "coordinates": [ring]}
    )
    pad = FOOTPRINT_PAD_PX * max(abs(transform.a), abs(transform.e))
    geom = mapping(shape(geom).buffer(pad))
    return rasterize(
        [(geom, 1)], out_shape=tuple(shape_hw), transform=transform,
        fill=0, dtype="uint8",
    ).astype(bool)


def _serial_retry_attempts() -> int:
    """Phase 2 serial retry budget per failed tile.

    Each retry is jitter-spaced (1–4s) and runs single-threaded, so
    there is no stampede effect. Production data showed tiles needing
    up to 3 attempts before recovering, so 3 is the right ceiling.
    """
    return 3


def _gdal_quiet_env() -> dict:
    """Extra GDAL env vars layered on top of _gdal_vsicurl_env() for the
    merge phase.

    GDAL emits raw stderr lines like
    `ERROR 1: Request for <range> failed with response_code=0` and
    decode chatter (`ZIPDecode: unknown compression method`) for every
    individual byte-range request that gets a dropped connection.
    Those events are already handled by the merge orchestrator;
    surfacing them at the GDAL layer just floods the log without
    adding diagnostic value. The orchestrator emits one concise line
    per per-tile event instead.
    """
    return {
        # Suppress the GDAL CPL debug stream entirely.
        "CPL_DEBUG": "OFF",
        # Quiet libcurl's per-request error chatter.
        "CPL_CURL_VERBOSE": "NO",
        # Redirect GDAL's CPL_LOG to a sink so any errors GDAL would
        # otherwise print to stderr go to /dev/null instead.
        "CPL_LOG": "NUL" if os.name == "nt" else "/dev/null",
    }


@contextlib.contextmanager
def _quiet_rasterio_logging():
    """Temporarily raise rasterio's GDAL-bridge loggers to WARNING.

    Rasterio installs a Python error handler that surfaces every GDAL
    `CPLError` as an `INFO` log line on `rasterio._err`. During a flaky
    merge those duplicate every connection drop and decode error 3-5
    times per failed tile attempt. The merge orchestrator already
    logs one concise line per outcome, so we silence the duplicate
    chatter for the merge duration and restore on exit.
    """
    targets = ("rasterio._err", "rasterio._io")
    saved = {name: logging.getLogger(name).level for name in targets}
    for name in targets:
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        yield
    finally:
        for name, level in saved.items():
            logging.getLogger(name).setLevel(level)


# Wall-clock cap for the whole COG merge: header opens, the parallel read and
# the serial retries together. Past it the merge gives up and returns no data,
# so the caller falls back to WMS or Sentinel-2 (#284).
STAC_MERGE_TIMEOUT_S = 600.0


def _drain(futures, deadline: float, on_result) -> bool:
    """Hand each finished future to ``on_result`` until all are done or the
    deadline passes. Returns True if the deadline passed first.

    ``as_completed`` with a timeout is what makes the cap real: without one it
    waits for ever when every in-flight call is stuck inside GDAL, and the
    loop body — where the old cap was checked — never runs (#284).
    """
    try:
        for fut in as_completed(futures, timeout=max(0.0, deadline - time.monotonic())):
            on_result(fut)
    except FuturesTimeout:
        return True
    return False


@functools.lru_cache(maxsize=1)
def _cpl_cleanup_tls():
    """``CPLCleanupTLS`` from the GDAL library rasterio itself loaded, or None.

    Loading the same file again returns the already-loaded module, so this is
    rasterio's GDAL, not a second copy.
    """
    import ctypes
    import ctypes.util
    import glob

    import rasterio

    site = os.path.dirname(os.path.dirname(rasterio.__file__))
    candidates = [
        p for p in glob.glob(os.path.join(site, "rasterio.libs", "*"))
        if "gdal" in os.path.basename(p).lower()
    ]
    system_gdal = ctypes.util.find_library("gdal")
    if system_gdal:
        candidates.append(system_gdal)
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate).CPLCleanupTLS
        except (OSError, AttributeError):
            continue
    logger.warning(
        "STAC Bild: CPLCleanupTLS not found — GDAL thread-local state is left "
        "to thread exit (see #284)"
    )
    return None


def _gdal_cleanup_thread_local() -> None:
    fn = _cpl_cleanup_tls()
    if fn is not None:
        fn()


def _gdal_task(fn):
    """Wrap a pool task that touches GDAL /vsicurl/ so it frees GDAL's
    thread-local state before it returns.

    The root cause of #284: a thread that has used /vsicurl/ hangs when it
    EXITS. GDAL frees its thread-local state (curl handles among it) from the
    thread-exit hook, and on Windows that hook runs under the loader lock,
    where the cleanup deadlocks. The thread never finishes exiting and keeps
    the loader lock, so every thread that starts or exits in the process
    after it blocks too — which is why other jobs' warps stalled. Freeing
    the state here, while the thread is still alive, leaves the exit hook
    nothing to do. Reproduced on this project's Windows host against
    dl1.lantmateriet.se: four header opens finished in 0.2 s and their
    threads never exited; with this cleanup they exit at once.

    It runs after every task, so a pool thread that exits at shutdown has
    always cleaned up after its last task. GDAL re-creates the state on
    demand for the next task on the same thread.
    """
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            _gdal_cleanup_thread_local()
    return run


def _abandon_pool(pool: ThreadPoolExecutor, timed_out: bool) -> None:
    """Shut a pool down. After a timeout, do not wait for the stuck threads:
    that wait is the hang. They stay blocked in GDAL until it returns, if it
    ever does; queued work is cancelled."""
    pool.shutdown(wait=not timed_out, cancel_futures=True)


class _MergeWatchdog:
    """Daemon thread that monitors merge progress and flags stalled tiles.

    Replaces the v1.5.4 heartbeat thread with a richer observer. It
    tracks per-attempt start times so any tile read that exceeds
    `stall_seconds` (default 60s) is logged as stalled — useful when
    the upstream server is silently rate-limiting and a connection
    just hangs.

    Watchdog is observational: Python threads cannot be killed, so a
    "stalled" tile keeps running until GDAL returns. It surfaces the
    condition so the user knows what's happening. The cap itself is enforced
    by the merge's own deadline (``_drain``), not by this thread, which only
    wakes every ``interval`` seconds.
    """

    def __init__(
        self,
        total_tiles: int,
        job=None,
        interval: float = 5.0,
        stall_seconds: float = 60.0,
        total_timeout_seconds: float = 600.0,
    ):
        self.total = total_tiles
        self.job = job
        self.interval = interval
        self.stall_seconds = stall_seconds
        self.total_timeout_seconds = total_timeout_seconds

        self._lock = threading.Lock()
        # idx -> attempt start time (current attempt only)
        self._in_flight: dict[int, float] = {}
        # idx values that are fully done (either succeeded or gave up)
        self._tiles_done: set[int] = set()
        self._attempts_failed = 0
        # Stall warnings deduplicated per idx so we don't spam every tick.
        self._stall_warned: set[int] = set()

        self._stop = threading.Event()
        self._timed_out = threading.Event()
        self._t0 = time.monotonic()
        self._thread: Optional[threading.Thread] = None

    def begin(self, idx: int) -> None:
        with self._lock:
            self._in_flight[idx] = time.monotonic()
            self._stall_warned.discard(idx)

    def end_ok(self, idx: int) -> None:
        with self._lock:
            self._in_flight.pop(idx, None)
            self._tiles_done.add(idx)

    def end_attempt_fail(self, idx: int) -> None:
        with self._lock:
            self._in_flight.pop(idx, None)
            self._attempts_failed += 1

    def end_perm_fail(self, idx: int) -> None:
        with self._lock:
            self._in_flight.pop(idx, None)
            self._tiles_done.add(idx)

    @property
    def timed_out(self) -> bool:
        return self._timed_out.is_set()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            now = time.monotonic()
            elapsed = now - self._t0
            with self._lock:
                in_flight = dict(self._in_flight)
                done = len(self._tiles_done)
                attempts_failed = self._attempts_failed
                stall_warned = self._stall_warned

            stalled = [
                (i, now - t) for i, t in in_flight.items()
                if now - t > self.stall_seconds and i not in stall_warned
            ]
            for i, age in stalled:
                logger.warning(
                    f"STAC Bild: tile {i + 1} stalled — {age:.0f}s in flight "
                    f"(GDAL_HTTP_TIMEOUT will trip at 60s)"
                )
                with self._lock:
                    self._stall_warned.add(i)

            logger.info(
                f"STAC Bild: watchdog — {done}/{self.total} done, "
                f"{len(in_flight)} in-flight, {attempts_failed} attempt(s) failed "
                f"({elapsed:.0f}s elapsed)"
            )
            if self.job:
                self.job.add_log(
                    f"...orthophoto progress: {done}/{self.total} done, "
                    f"{len(in_flight)} in-flight, {attempts_failed} attempt(s) "
                    f"failed ({elapsed:.0f}s)"
                )

            if elapsed > self.total_timeout_seconds:
                logger.error(
                    f"STAC Bild: watchdog — merge exceeded "
                    f"{self.total_timeout_seconds:.0f}s wall-clock cap; "
                    f"signalling abort"
                )
                self._timed_out.set()
                return

# STAC search endpoint (open — no auth required)
_SEARCH_HEADERS = {
    "User-Agent": "ArmaReforgerMapGenerator/1.0",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


def _wgs84_bbox_to_epsg3006_envelope(
    bbox_wgs84: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """
    Convert a WGS84 (west, south, east, north) bbox to the EPSG:3006 envelope
    that fully contains its four corners. See fetch_stac_orthophoto() for why
    SW+NE-only is insufficient.
    """
    from pyproj import Transformer

    w, s, e, n = bbox_wgs84
    to_3006 = Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True)
    corner_lons = [w, e, e, w]
    corner_lats = [s, s, n, n]
    xs, ys = to_3006.transform(corner_lons, corner_lats)
    return (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))


def _gdal_vsicurl_env() -> dict:
    """
    Return GDAL environment variables for authenticated VSICURL access.

    GDAL uses these at the C level to attach Basic Auth to every HTTP
    range request made by rasterio when opening /vsicurl/ paths.
    """
    return {
        "GDAL_HTTP_AUTH": "BASIC",
        "GDAL_HTTP_USERPWD": (
            f"{lm_config.LANTMATERIET_CONFIG.username}:{lm_config.LANTMATERIET_CONFIG.password}"
        ),
        "GDAL_HTTP_TIMEOUT": "60",
        # Abort a connection that never opens, or one that trickles: under
        # LOW_SPEED_LIMIT bytes/s for LOW_SPEED_TIME seconds, curl gives up
        # instead of holding the read (and its thread) open (#284).
        "GDAL_HTTP_CONNECTTIMEOUT": "20",
        "GDAL_HTTP_LOW_SPEED_TIME": "30",
        "GDAL_HTTP_LOW_SPEED_LIMIT": "1024",
        # Disable directory listing — we know exactly which files we want
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        # Allow COG range reads on .tif/.tiff files
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
        # Merge consecutive ranges into a single HTTP request for speed
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        # Retry individual range requests inside one read when dl1.lantmateriet.se
        # drops the connection mid-flight (observed as response_code=0 →
        # ZIPDecode: unknown compression method). GDAL retries the HTTP
        # request at the curl layer before bubbling the failure up.
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
    }


def _note_not_covered(outcome: Optional[dict], reason: str) -> None:
    """Record that STAC Bild returned None because it has no imagery here.

    Every other ``None`` from :func:`fetch_stac_orthophoto` is a failure, and
    the caller flags the job when it then falls back (#298). Only the
    catalogue's own coverage counts as "not covered"; a site that is not
    marked here defaults to a failure, so a new ``return None`` that nobody
    classified shows up as a flag rather than going quiet.
    """
    if outcome is not None:
        outcome["not_covered"] = reason


def _cog_merge_rgb(
    vsicurl_hrefs: list[str],
    epsg3006_bounds: tuple[float, float, float, float],
    target_width: int,
    target_height: int,
    job=None,
    catalogue_gap: Optional[str] = None,
    allow_fillable_holes: bool = False,
    merge_timeout_s: float = STAC_MERGE_TIMEOUT_S,
    outcome: Optional[dict] = None,
) -> tuple[Optional[np.ndarray], object]:
    """
    Open COG tiles via VSICURL and merge the RGB bands over the target bbox.

    ``merge_timeout_s`` caps the whole merge — header opens, parallel read and
    serial retries. Past it the merge returns ``(None, None)`` so the caller
    falls back, and the stuck threads are left behind, not waited for (#284).
    They and the dataset handles they hold are leaked until GDAL returns; a
    handle another thread may still be reading is never closed, since closing
    it under GDAL can crash the process.

    ``catalogue_gap`` is the caller's explanation of a coverage shortfall it
    already knows about from the search, quoted if the nodata gate rejects
    the mosaic.

    ``allow_fillable_holes``: the caller can fill nodata from a base image,
    so a mosaic over the nodata limit is returned (with its holes) instead of
    rejected — but only when no tile failed to download and the mosaic is at
    least ``MIN_FILL_COVERAGE`` covered. Anything else is rejected as before.

    Uses rasterio.merge() with a bounds constraint so GDAL issues HTTP range
    requests only for the pixels we need. The merged array preserves the
    source COG's native resolution; the caller resamples to the final size
    in the EPSG:3006 → WGS84 warp step.

    Why no explicit `res=`: passing a target resolution computed as
    `(x_max - x_min) / target_width` almost never matches the COG's native
    pixel size, so rasterio resamples each source tile separately into the
    target grid. Because each tile's pixel grid origin is independent, the
    fractional offset can leave 1-pixel-wide unfilled columns between tiles —
    which `nodata=0` then renders as the black streak in issue #65. Using
    the source's native resolution keeps tile windows on a single shared
    pixel grid and removes the seam.

    Args:
        vsicurl_hrefs: List of '/vsicurl/https://dl1.lantmateriet.se/...' paths.
        epsg3006_bounds: (x_min, y_min, x_max, y_max) in EPSG:3006 (metres).
        target_width: Output pixel width (used only for the overview hint).
        target_height: Output pixel height.

    Returns:
        (merged_rgb_array, affine_transform) where the array has shape
        (3, H, W) in uint8. Returns (None, None) on failure.
    """
    import rasterio
    from affine import Affine
    from rasterio.crs import CRS
    from rasterio.env import Env
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import from_bounds as window_from_bounds

    x_min, y_min, x_max, y_max = epsg3006_bounds
    n_hrefs = len(vsicurl_hrefs)
    target_crs = CRS.from_epsg(3006)
    workers = _default_workers()
    read_workers = _default_read_workers()
    max_serial_retries = _serial_retry_attempts()
    deadline = time.monotonic() + merge_timeout_s

    def _gave_up(stage: str) -> None:
        logger.error(
            f"STAC Bild: gave up {stage} after the {merge_timeout_s:.0f}s cap — "
            f"stuck GDAL calls are left behind; falling back"
        )
        if job:
            job.add_log(
                f"Lantmäteriet orthophoto did not respond within "
                f"{merge_timeout_s:.0f}s ({stage}) — falling back to another "
                f"imagery source",
                "warning",
            )

    # --------------------------------------------------------------
    # 1. Parallel COG header opens
    #
    # Each rasterio.open(/vsicurl/...) is a small HTTP range-request
    # round-trip; doing them serially scales with len(hrefs). Open in
    # threads so we trade ~50 sequential round-trips for ~50/workers.
    # Results are reassembled in input order so the merge's
    # "first-wins / newest-first" semantics are preserved.
    # --------------------------------------------------------------
    open_results: list[Optional[tuple]] = [None] * n_hrefs

    def _open_one(idx_href: tuple[int, str]) -> tuple[int, Optional[object], Optional[object], Optional[str]]:
        """Open one COG, decide whether to skip or WarpedVRT-wrap it.

        Returns (idx, dataset_for_merge, source_handle, log_line).
        dataset_for_merge is None if the tile was skipped or failed.
        source_handle is the underlying rasterio handle to close later;
        if it equals dataset_for_merge, no VRT is in play.
        """
        idx, href = idx_href
        with Env(**_gdal_vsicurl_env()):
            try:
                ds = rasterio.open(href)
            except Exception as exc:
                return idx, None, None, f"Could not open COG {href}: {exc}"
            # STAC Bild's primary collection is EPSG:3006 4-band RGBI, but
            # sibling collections (e.g. se1g — historic single-band
            # panchromatic) sometimes surface in the same search result.
            # A windowed multi-band read on a 1-band tile would raise
            # "band index out of range" and abort the merge. Skip those.
            # filter_true_colour_items() already drops them by spektraltyp
            # before selection; this is the backstop for items without one.
            if ds.count < 3:
                return (
                    idx,
                    None,
                    ds,
                    f"STAC Bild: skipping COG {idx + 1}/{n_hrefs} — "
                    f"{ds.count}-band source (need ≥3 for RGB merge): {href}",
                )
            # Sibling collections occasionally surface in a different CRS;
            # wrap mismatched tiles in a WarpedVRT that lazily reprojects
            # to EPSG:3006 on read so all tiles share one CRS.
            if ds.crs != target_crs:
                vrt = WarpedVRT(ds, crs=target_crs, resampling=Resampling.bilinear)
                return (
                    idx,
                    vrt,
                    ds,
                    f"STAC Bild: opened COG {idx + 1}/{n_hrefs} "
                    f"({ds.width}×{ds.height} px native, "
                    f"reprojecting {ds.crs.to_string()} → EPSG:3006)",
                )
            return (
                idx,
                ds,
                ds,
                f"STAC Bild: opened COG {idx + 1}/{n_hrefs} "
                f"({ds.width}×{ds.height} px native)",
            )

    open_start = time.monotonic()

    def _take_open(fut) -> None:
        entry = fut.result()
        open_results[entry[0]] = entry

    # No `with`: leaving a with-block waits for every thread, which is the
    # hang this cap exists to escape (#284). The header opens are where the
    # observed stall sat, and they used to have no cap at all.
    open_pool = ThreadPoolExecutor(max_workers=workers)
    open_timed_out = False
    try:
        futures = [open_pool.submit(_gdal_task(_open_one), (i, h)) for i, h in enumerate(vsicurl_hrefs)]
        open_timed_out = _drain(futures, deadline, _take_open)
    finally:
        _abandon_pool(open_pool, open_timed_out)

    if open_timed_out:
        # Close only what finished opening: those handles are ours. A hung
        # open owns nothing reachable from here.
        for entry in open_results:
            if entry is None:
                continue
            _, ds_for_merge, src_handle, _ = entry
            for h in (ds_for_merge, src_handle):
                if h is None:
                    continue
                try:
                    h.close()
                except Exception:
                    pass
        _gave_up("opening COG headers")
        return None, None

    # Assemble in newest-first input order — "first wins" depends on it.
    datasets: list = []
    source_handles: list = []
    skipped_single_band = 0
    failed_opens = 0
    for entry in open_results:
        if entry is None:
            continue
        _, ds_for_merge, src_handle, log_line = entry
        if log_line:
            logger.info(log_line)
        if src_handle is not None and ds_for_merge is None:
            # opened but skipped (e.g. <3 bands); still close later
            skipped_single_band += 1
            source_handles.append(src_handle)
            continue
        if ds_for_merge is None:
            # open failed
            failed_opens += 1
            continue
        datasets.append(ds_for_merge)
        source_handles.append(src_handle)

    open_elapsed = time.monotonic() - open_start
    skip_note = (
        f" ({skipped_single_band} skipped as <3-band)"
        if skipped_single_band else ""
    )
    logger.info(
        f"STAC Bild: opened {len(datasets)}/{n_hrefs} COG headers "
        f"in {open_elapsed:.1f}s{skip_note} (workers={workers})"
    )
    if job:
        job.add_log(
            f"Opened {len(datasets)}/{n_hrefs} Lantmäteriet COG tile headers "
            f"in {open_elapsed:.1f}s — starting parallel windowed read..."
        )

    if not datasets:
        for h in source_handles:
            try:
                h.close()
            except Exception:
                pass
        return None, None

    # Hint GDAL toward a coarse overview level when one would suffice:
    # pick a target resolution that yields roughly `target_width` pixels at
    # the requested bounds. Each tile read passes out_shape=, so GDAL picks
    # the closest source overview whose resolution is finer or equal —
    # tile windows stay grid-aligned across tiles.
    approx_res = max(
        (x_max - x_min) / max(target_width, 1),
        (y_max - y_min) / max(target_height, 1),
    )

    # Snap bounds to integer multiples of approx_res (equivalent to
    # rasterio.merge's target_aligned_pixels=True) so every tile resamples
    # into the same shared pixel grid — no sub-pixel slivers between tiles.
    x_min_s = math.floor(x_min / approx_res) * approx_res
    y_min_s = math.floor(y_min / approx_res) * approx_res
    x_max_s = math.ceil(x_max / approx_res) * approx_res
    y_max_s = math.ceil(y_max / approx_res) * approx_res

    out_w = max(1, int(round((x_max_s - x_min_s) / approx_res)))
    out_h = max(1, int(round((y_max_s - y_min_s) / approx_res)))
    out_transform = Affine.translation(x_min_s, y_max_s) * Affine.scale(
        approx_res, -approx_res
    )

    logger.info(
        f"STAC Bild: merging {len(datasets)} tiles at "
        f"approx_res={approx_res:.2f} m/px over bounds "
        f"{int(x_max - x_min)}×{int(y_max - y_min)} m "
        f"→ output {out_w}×{out_h} px "
        f"(phase 1: {read_workers} parallel workers, "
        f"phase 2: up to {max_serial_retries} serial retries)"
    )
    if job:
        job.add_log(
            f"Reading {len(datasets)} orthophoto tile windows: "
            f"phase 1 parallel ({read_workers} workers), "
            f"phase 2 serial retry for any failures..."
        )

    merge_start = time.monotonic()
    merged = np.zeros((3, out_h, out_w), dtype=np.uint8)

    # Per-tile result slot. Populated by either Phase 1 (parallel) or
    # Phase 2 (serial retry). Tiles that overlap the output bbox but
    # legitimately have no pixels in range stay None — same as before.
    results: list[Optional[tuple]] = [None] * len(datasets)

    watchdog = _MergeWatchdog(
        len(datasets), job=job,
        total_timeout_seconds=max(0.0, deadline - time.monotonic()),
    )
    watchdog.start()
    # Set when the deadline passes with reads still running: those threads
    # may be inside a dataset, so the handles must not be closed under them.
    aborted = False

    # _read_tile_once returns one of three outcome tuples:
    #   ("ok",   idx, rs, re, cs, ce, buf, elapsed)
    #   ("skip", idx)                              — tile doesn't overlap
    #   ("fail", idx, exc_repr)                    — read raised, not retried here
    def _read_tile_once(idx_ds: tuple[int, object]) -> tuple:
        idx, ds = idx_ds
        watchdog.begin(idx)
        t0 = time.monotonic()
        # Layer the merge-only quiet env on top of the auth env. Per-worker
        # GDAL_NUM_THREADS=2 lets each tile's own decode use 2 GDAL
        # threads; bounded total ≈ workers × 2 stays sane.
        env = {
            **_gdal_vsicurl_env(),
            **_gdal_quiet_env(),
            "GDAL_NUM_THREADS": "2",
        }
        try:
            with Env(**env):
                tx_min, ty_min, tx_max, ty_max = ds.bounds
                ix_min = max(x_min_s, tx_min)
                ix_max = min(x_max_s, tx_max)
                iy_min = max(y_min_s, ty_min)
                iy_max = min(y_max_s, ty_max)
                if ix_min >= ix_max or iy_min >= iy_max:
                    return ("skip", idx)

                col_start = int(round((ix_min - x_min_s) / approx_res))
                col_end = int(round((ix_max - x_min_s) / approx_res))
                row_start = int(round((y_max_s - iy_max) / approx_res))
                row_end = int(round((y_max_s - iy_min) / approx_res))
                col_end = min(col_end, out_w)
                row_end = min(row_end, out_h)
                dest_h = row_end - row_start
                dest_w = col_end - col_start
                if dest_h <= 0 or dest_w <= 0:
                    return ("skip", idx)

                src_window = window_from_bounds(
                    ix_min, iy_min, ix_max, iy_max, transform=ds.transform
                )
                buf = ds.read(
                    indexes=[1, 2, 3],
                    window=src_window,
                    out_shape=(3, dest_h, dest_w),
                    resampling=Resampling.bilinear,
                    boundless=True,
                    fill_value=0,
                )
            return (
                "ok",
                idx,
                row_start,
                row_end,
                col_start,
                col_end,
                buf,
                time.monotonic() - t0,
            )
        except Exception as exc:
            # Short-form so the log line stays readable. The full GDAL
            # error is in CPL_LOG anyway — for live debugging set
            # CPL_DEBUG=ON via env to restore the verbose stream.
            exc_repr = type(exc).__name__
            if str(exc):
                exc_repr = f"{exc_repr}: {str(exc).splitlines()[0][:120]}"
            return ("fail", idx, exc_repr)

    try:
        with _quiet_rasterio_logging():
            # ----- Phase 1 — bounded parallel, single attempt per tile.
            phase1_start = time.monotonic()
            logger.info(
                f"STAC Bild: phase 1/2 — parallel single-attempt read "
                f"({read_workers} workers, {len(datasets)} tiles)"
            )
            if job:
                job.add_log(
                    f"Phase 1: parallel read of {len(datasets)} tiles "
                    f"with {read_workers} workers..."
                )

            failed_in_phase1: list[tuple[int, object]] = []
            phase1_ok = 0

            def _take_read(fut) -> None:
                nonlocal phase1_ok
                outcome = fut.result()
                kind = outcome[0]
                idx = outcome[1]
                if kind == "ok":
                    results[idx] = outcome[1:]   # (idx, rs, re, cs, ce, buf, elapsed)
                    watchdog.end_ok(idx)
                    phase1_ok += 1
                elif kind == "skip":
                    # Doesn't overlap output — count as done, no fail.
                    watchdog.end_ok(idx)
                else:  # "fail"
                    watchdog.end_attempt_fail(idx)
                    failed_in_phase1.append(fut_to_idx_ds[fut])
                    # One concise log line per failure replaces the
                    # 5-15 lines of GDAL chatter we used to emit.
                    logger.info(
                        f"STAC Bild: tile {idx + 1} → phase 2 "
                        f"({outcome[2]})"
                    )

            # No `with` — see the open phase (#284).
            read_pool = ThreadPoolExecutor(max_workers=read_workers)
            try:
                fut_to_idx_ds = {
                    read_pool.submit(_gdal_task(_read_tile_once), (i, ds)): (i, ds)
                    for i, ds in enumerate(datasets)
                }
                aborted = _drain(fut_to_idx_ds, deadline, _take_read)
            finally:
                _abandon_pool(read_pool, aborted)

            phase1_elapsed = time.monotonic() - phase1_start
            logger.info(
                f"STAC Bild: phase 1 done in {phase1_elapsed:.1f}s — "
                f"{phase1_ok} ok, {len(failed_in_phase1)} deferred"
            )
            if job:
                job.add_log(
                    f"Phase 1 complete in {phase1_elapsed:.1f}s — "
                    f"{phase1_ok} ok, {len(failed_in_phase1)} deferred to phase 2"
                )

            # ----- Phase 2 — serial retry sweep with jittered backoff.
            permanent_failures = 0
            if failed_in_phase1 and not aborted:
                phase2_start = time.monotonic()
                logger.info(
                    f"STAC Bild: phase 2/2 — serial retry sweep "
                    f"({len(failed_in_phase1)} tiles, up to "
                    f"{max_serial_retries} attempts each, jittered backoff)"
                )
                if job:
                    job.add_log(
                        f"Phase 2: retrying {len(failed_in_phase1)} tile(s) "
                        f"serially with jittered backoff..."
                    )

                recovered = 0
                # Each serial attempt runs on this one-thread pool so it can be
                # waited on with a timeout: called inline, a stuck read would
                # hold the merge past the cap (#284).
                serial_pool = ThreadPoolExecutor(max_workers=1)
                try:
                    for idx, ds in failed_in_phase1:
                        if time.monotonic() >= deadline:
                            aborted = True
                            break
                        success = False
                        for attempt in range(max_serial_retries):
                            # Jittered linear backoff: 1.0–2.5s, 1.0–4.0s, 1.0–5.5s.
                            # First attempt waits too — server needs to cool off
                            # from Phase 1's load before we hit it again.
                            sleep_for = 1.0 + random.uniform(0, 1.5 * (attempt + 1))
                            time.sleep(min(sleep_for, max(0.0, deadline - time.monotonic())))
                            try:
                                outcome = serial_pool.submit(_gdal_task(_read_tile_once), (idx, ds)).result(
                                    timeout=max(0.0, deadline - time.monotonic())
                                )
                            except FuturesTimeout:
                                aborted = True
                                break
                            if outcome[0] == "ok":
                                results[idx] = outcome[1:]
                                watchdog.end_ok(idx)
                                recovered += 1
                                success = True
                                logger.info(
                                    f"STAC Bild: tile {idx + 1} recovered "
                                    f"(serial attempt {attempt + 1})"
                                )
                                break
                            elif outcome[0] == "skip":
                                # Shouldn't normally happen on retry (overlap
                                # is deterministic) but handle it cleanly.
                                watchdog.end_ok(idx)
                                success = True
                                break
                            else:
                                watchdog.end_attempt_fail(idx)
                        if aborted:
                            break
                        if not success:
                            watchdog.end_perm_fail(idx)
                            permanent_failures += 1
                            logger.warning(
                                f"STAC Bild: tile {idx + 1} permanently failed "
                                f"after {max_serial_retries} serial retries"
                            )
                finally:
                    _abandon_pool(serial_pool, aborted)

                phase2_elapsed = time.monotonic() - phase2_start
                logger.info(
                    f"STAC Bild: phase 2 done in {phase2_elapsed:.1f}s — "
                    f"{recovered} recovered, {permanent_failures} permanent fail"
                )
                if job:
                    job.add_log(
                        f"Phase 2 complete in {phase2_elapsed:.1f}s — "
                        f"{recovered} recovered, {permanent_failures} permanent"
                    )
            else:
                # No failures in Phase 1 (or already timed out).
                # `permanent_failures` already initialised to 0 above.
                pass

            if aborted:
                _gave_up("reading tile windows")
                return None, None

            # ----- First-wins composite in newest-first input order.
            # A pixel is filled only if every band is still 0 (nodata).
            # Matches rasterio.merge's method='first' + nodata=0 semantics.
            for r in results:
                if r is None:
                    continue
                _, rs, re_, cs, ce, buf, _ = r
                region = merged[:, rs:re_, cs:ce]
                is_nodata = (region == 0).all(axis=0)
                if not is_nodata.any():
                    continue
                np.copyto(region, buf, where=is_nodata[np.newaxis, :, :])
    except Exception as exc:
        logger.error(f"STAC Bild: merge failed: {exc}")
        return None, None
    finally:
        watchdog.stop()
        if aborted:
            # A read may still be inside any of these datasets; closing one
            # under GDAL can take the whole process down. Leak them instead.
            datasets = []
            source_handles = []
        # Close VRT wrappers before the DatasetReaders they wrap.
        for ds in datasets:
            if ds in source_handles:
                continue
            try:
                ds.close()
            except Exception:
                pass
        for h in source_handles:
            try:
                h.close()
            except Exception:
                pass

    merge_elapsed = time.monotonic() - merge_start
    merged_mb = merged.nbytes / (1024 * 1024)
    fail_note = (
        f" — {permanent_failures} tile(s) permanently failed (within tolerance)"
        if permanent_failures else ""
    )
    logger.info(
        f"STAC Bild: range-merge complete in {merge_elapsed:.1f}s "
        f"({merged.shape[2]}×{merged.shape[1]} px, {merged_mb:.0f} MB in-memory)"
        f"{fail_note}"
    )
    if job:
        job.add_log(
            f"COG range-merge complete in {merge_elapsed:.1f}s "
            f"({merged.shape[2]}×{merged.shape[1]} px, {merged_mb:.0f} MB)"
            f"{fail_note}"
        )

    # Hard fail if upstream coverage was so degraded that the merged
    # mosaic would have visible holes. A few permanent failures are OK
    # because newer-first overlap usually fills them in, but if more
    # than a third of tiles are lost the user should see a clear error
    # rather than a quietly-degraded orthophoto.
    if permanent_failures and permanent_failures > max(1, len(datasets) // 3):
        logger.error(
            f"STAC Bild: too many tile read failures "
            f"({permanent_failures}/{len(datasets)}) — orthophoto coverage "
            f"would be unacceptably degraded; aborting STAC Bild"
        )
        return None, None

    # Coverage gate. The tile-count check above is about *attempts*; this is
    # about the result. A handful of failed tiles is usually harmless because
    # an overlapping older tile fills the gap — but an edge tile has nothing
    # behind it, so even one failure can leave a large visible hole. Check the
    # mosaic itself and let the caller fall back to WMS / Sentinel-2, which is
    # what the "every service failure is non-fatal, return None" rule wants.
    void = nodata_fraction(merged)
    if void > MAX_NODATA_FRACTION:
        # Name the actual cause. Quoting the failure count alone sent the
        # first investigation after download errors when the real problem
        # was that the catalogue had no imagery for part of the area — and
        # blaming the catalogue alone hid that the tiles covering the hole
        # were 1-band ones the merge had skipped.
        causes = []
        if failed_opens:
            causes.append(f"{failed_opens} tile(s) failed to open")
        if permanent_failures:
            causes.append(f"{permanent_failures} tile(s) failed to download")
        if skipped_single_band:
            causes.append(
                f"{skipped_single_band} tile(s) skipped as <3-band"
            )
        if catalogue_gap:
            causes.append(catalogue_gap)
        cause = "; ".join(causes) or (
            "no tile failed to download — the catalogue has no imagery "
            "covering part of this area"
        )
        if (
            allow_fillable_holes
            and not permanent_failures
            and not failed_opens
            and 1 - void >= MIN_FILL_COVERAGE
        ):
            logger.warning(
                f"STAC Bild: merged orthophoto is {void:.1%} nodata ({cause}) "
                f"— keeping it and filling the gaps from a lower-resolution "
                f"base"
            )
            if job:
                job.add_log(
                    f"Lantmäteriet orthophoto covers {1 - void:.1%} of this "
                    f"area — filling the rest from a lower-resolution source",
                    "warning",
                )
            return merged, out_transform
        logger.error(
            f"STAC Bild: merged orthophoto is {void:.1%} nodata "
            f"(limit {MAX_NODATA_FRACTION:.1%}; {cause}) — falling back to a "
            f"lower-resolution source rather than shipping an image with "
            f"holes in it"
        )
        if job:
            job.add_log(
                f"Lantmäteriet orthophoto covers only {1 - void:.1%} of this "
                f"area — falling back to another imagery source",
                "warning",
            )
        if not permanent_failures and not failed_opens:
            # Every tile arrived: the hole is the catalogue's, not a failure.
            _note_not_covered(outcome, "partial catalogue coverage")
        return None, None

    if void:
        logger.info(f"STAC Bild: mosaic is {void:.3%} nodata (within limit)")

    return merged, out_transform


def _base_fetch_dims(width: int, height: int) -> tuple[int, int]:
    """Scale ``width x height`` so the longer side is at most FILL_BASE_MAX_DIM."""
    scale = min(1.0, FILL_BASE_MAX_DIM / max(width, height, 1))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _decode_rgb(data: bytes) -> Optional[np.ndarray]:
    """PNG/JPEG bytes → ``(3, H, W)`` uint8, or None if undecodable."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(img.convert("RGB")).transpose(2, 0, 1).copy()
    except Exception as exc:
        logger.warning(f"STAC Bild: fill base image could not be decoded: {exc}")
        return None


def _paste_base_into_holes(
    merged: np.ndarray,
    merged_transform,
    base: np.ndarray,
    base_bbox_wgs84: tuple[float, float, float, float],
) -> None:
    """Warp ``base`` (EPSG:4326) onto the mosaic grid and copy it into the
    pixels where all three bands are 0. In place, strip by strip.

    All three bands, not any: real lake water bottoms out at (0, 16, 12), so
    a zero red band is imagery, not a hole.

    Done in EPSG:3006 *before* the Lanczos warp to WGS84, so that warp runs
    over a hole-free mosaic. Filling after it would miss the dark, non-zero
    ringing Lanczos leaves along every hole edge.
    """
    from affine import Affine
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject

    _, height, width = merged.shape
    base_transform = from_bounds(*base_bbox_wgs84, base.shape[2], base.shape[1])
    src_crs = CRS.from_epsg(4326)
    dst_crs = CRS.from_epsg(3006)

    for r0 in range(0, height, FILL_STRIP_ROWS):
        r1 = min(height, r0 + FILL_STRIP_ROWS)
        strip = merged[:, r0:r1, :]
        holes = (strip == 0).all(axis=0)
        if not holes.any():
            continue
        warped = np.zeros_like(strip)
        reproject(
            source=base,
            destination=warped,
            src_transform=base_transform,
            src_crs=src_crs,
            dst_transform=merged_transform * Affine.translation(0, r0),
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
        np.copyto(strip, warped, where=holes[np.newaxis, :, :])


async def _fill_holes_from_base(
    merged: np.ndarray,
    merged_transform,
    fill_source,
) -> bool:
    """Fill the mosaic's nodata from ``fill_source`` in place.

    ``fill_source(bbox_wgs84, width, height)`` is an async callable returning
    image bytes (or None) covering that WGS84 box. The box asked for is the
    WGS84 envelope of the whole mosaic, so the base reaches every corner of
    the EPSG:3006 grid. Returns True if a base was pasted in.
    """
    from rasterio.warp import transform_bounds

    _, h, w = merged.shape
    x_min, y_max = merged_transform * (0, 0)
    x_max, y_min = merged_transform * (w, h)
    base_bbox = transform_bounds(
        "EPSG:3006", "EPSG:4326", x_min, y_min, x_max, y_max, densify_pts=21
    )
    bw, bh = _base_fetch_dims(w, h)
    try:
        data = await fill_source(base_bbox, bw, bh)
    except Exception as exc:
        logger.warning(f"STAC Bild: fill base fetch failed: {exc}")
        return False
    if not data:
        logger.warning("STAC Bild: no base imagery to fill the gaps with")
        return False

    base = await asyncio.to_thread(_decode_rgb, data)
    if base is None:
        return False
    await asyncio.to_thread(
        _paste_base_into_holes, merged, merged_transform, base, base_bbox
    )
    return True


async def fetch_stac_orthophoto(
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    job=None,
    fill_source=None,
    outcome: Optional[dict] = None,
) -> Optional[bytes]:
    """
    Fetch the most recent orthophoto for a bbox from Lantmäteriet STAC Bild.

    Drop-in replacement for fetch_historical_orthophoto() — same signature,
    same PNG output format. Returns None on any failure so the caller can
    fall back to the WMS service or Sentinel-2.

    Args:
        bbox_wgs84: (west, south, east, north) in WGS84 degrees.
        width: Output image width in pixels.
        height: Output image height in pixels.
        job: Optional MapGenerationJob for progress logging.
        fill_source: Optional async ``(bbox_wgs84, width, height) -> bytes``
            giving lower-resolution imagery to fill nodata with (see
            MIN_FILL_COVERAGE). Without it a mosaic over the nodata limit is
            rejected, as before.
        outcome: Optional dict. When this returns None because the catalogue
            has no (or too little) imagery for the area, or no credentials
            are configured, ``outcome["not_covered"]`` says so. Any other
            None is a failure (#298).

    Returns:
        PNG image bytes, or None on failure.
    """
    if not lm_config.LANTMATERIET_CONFIG.has_credentials():
        logger.info(
            "No Lantmäteriet credentials configured — skipping STAC Bild orthophoto"
        )
        _note_not_covered(outcome, "no credentials")
        return None

    w, s, e, n = bbox_wgs84
    search_url = f"{lm_config.LANTMATERIET_CONFIG.stac_bild_endpoint}search"
    query = {
        "bbox": [w, s, e, n],
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],  # newest imagery first
        "limit": STAC_SEARCH_PAGE_SIZE,
    }

    # ------------------------------------------------------------------ #
    # 1. Search for tiles covering our bbox (open endpoint, no auth).
    #
    # Follow the STAC `next` links instead of taking the first page. The
    # catalogue is sorted newest-first by acquisition *time*, not position,
    # so one page does not cover the map: on the Hammarö map page 1 held 50
    # of 151 items and left the south-east corner unrequested entirely.
    # Paging is cheap — these are open metadata requests, and the coverage
    # pass below then downloads *fewer* COGs than the old single page did.
    # ------------------------------------------------------------------ #
    try:
        if job:
            job.add_log("Searching Lantmäteriet STAC Bild for recent orthophotos...")

        features = []
        body = query
        async with httpx.AsyncClient(timeout=60.0) as client:
            for page in range(STAC_SEARCH_MAX_PAGES):
                resp = await client.post(
                    search_url, json=body, headers=_SEARCH_HEADERS
                )
                resp.raise_for_status()
                payload = resp.json()
                page_feats = payload.get("features", [])
                features.extend(page_feats)
                body = _next_search_body(payload)
                if not body or not page_feats:
                    break

    except Exception as exc:
        logger.warning(f"STAC Bild search failed: {exc}")
        return None

    if not features:
        logger.info(
            f"STAC Bild: no orthophoto tiles found for bbox "
            f"[{w:.3f},{s:.3f},{e:.3f},{n:.3f}]"
        )
        _note_not_covered(outcome, "no tiles")
        return None

    found = len(features)

    # Only true-colour tiles count towards coverage — see
    # TRUE_COLOUR_SPECTRAL_TYPES. Filter first, then select.
    features, excluded = filter_true_colour_items(features)
    excluded_note = (
        f"{sum(excluded.values())} excluded as not true colour: "
        f"{describe_excluded(excluded)}"
        if excluded else "none excluded"
    )
    if not features:
        logger.info(
            f"STAC Bild: none of the {found} item(s) for bbox "
            f"[{w:.3f},{s:.3f},{e:.3f},{n:.3f}] is true colour ({excluded_note})"
        )
        _note_not_covered(outcome, "no true-colour tiles")
        return None

    # Keep only the items that contribute ground nobody newer already covers.
    features, covered = select_covering_items(features, (w, s, e, n))
    logger.info(
        f"STAC Bild: search returned {found} item(s) across "
        f"{(found + STAC_SEARCH_PAGE_SIZE - 1) // STAC_SEARCH_PAGE_SIZE} page(s) "
        f"({excluded_note}); {len(features)} needed to cover the area "
        f"({covered:.1%} covered)"
    )
    catalogue_gap = None
    if covered < 0.999:
        # Not fatal on its own — the nodata gate after the merge decides.
        # Say it here too, because this is where the *reason* is known.
        catalogue_gap = (
            f"the catalogue has true-colour imagery for only {covered:.1%} of "
            f"this area ({found} item(s) found, {excluded_note})"
        )
        logger.warning(
            f"STAC Bild: {catalogue_gap} — the orthophoto will have gaps"
        )

    # Items are already sorted newest-first. Find the most recent year
    # present in the results so we can report it in the log.
    newest_datetime = features[0].get("properties", {}).get("datetime", "")
    newest_year = newest_datetime[:4] if newest_datetime else "unknown"

    if job:
        job.add_log(
            f"Found {len(features)} orthophoto tile(s) "
            f"(most recent: {newest_year}), reading via COG range requests..."
        )

    # ------------------------------------------------------------------ #
    # 2. Build /vsicurl/ paths for each item's "data" asset
    #    Items are sorted newest-first; rasterio.merge uses 'first' method
    #    by default, so newer tiles take priority over older ones where they
    #    overlap.
    # ------------------------------------------------------------------ #
    vsicurl_hrefs: list[str] = []
    for feat in features:
        href = feat.get("assets", {}).get("data", {}).get("href", "")
        if href.startswith("https://"):
            vsicurl_hrefs.append(f"/vsicurl/{href}")
        else:
            logger.debug(f"Skipping item with unexpected href: {href!r}")

    if not vsicurl_hrefs:
        logger.warning("STAC Bild: no valid data asset HREFs in search results")
        return None

    # ------------------------------------------------------------------ #
    # 3. Convert WGS84 bbox to EPSG:3006 for the COG bounds query.
    #
    # A WGS84 lat/lon rectangle is *not* an axis-aligned rectangle in
    # EPSG:3006 — its four corners project to a trapezoid because the
    # meridians converge. Transforming only the SW and NE corners (the
    # pre-v1.3.4 behaviour) loses the wings of the trapezoid: tiles that
    # actually cover the eastern and western edges of the WGS84 area fall
    # outside the merge bounds and the resulting orthophoto has missing
    # strips near those edges. We project all four corners and take the
    # axis-aligned envelope so every WGS84 corner is inside the merge bbox.
    # ------------------------------------------------------------------ #
    try:
        x_min, y_min, x_max, y_max = _wgs84_bbox_to_epsg3006_envelope((w, s, e, n))
    except Exception as exc:
        logger.error(f"STAC Bild: EPSG:4326 → EPSG:3006 transform failed: {exc}")
        return None

    # ------------------------------------------------------------------ #
    # 4. COG windowed merge (synchronous; rasterio issues HTTP range reqs)
    #
    # Run on a worker thread via asyncio.to_thread so the event loop stays
    # responsive — otherwise the 30-300s blocking merge freezes the FastAPI
    # /job/{id} polling endpoint and the web UI activity log can't update
    # even though job.add_log entries are being appended in the background.
    # ------------------------------------------------------------------ #
    merged_rgb, src_transform = await asyncio.to_thread(
        _cog_merge_rgb,
        vsicurl_hrefs,
        epsg3006_bounds=(x_min, y_min, x_max, y_max),
        target_width=width,
        target_height=height,
        job=job,
        catalogue_gap=catalogue_gap,
        allow_fillable_holes=fill_source is not None,
        outcome=outcome,
    )

    if merged_rgb is None:
        logger.warning("STAC Bild: COG merge returned no data")
        return None

    logger.info(
        f"STAC Bild: COG merge produced {merged_rgb.shape[2]}×{merged_rgb.shape[1]} px "
        f"RGB array (EPSG:3006)"
    )

    # Fill nodata inside the box — a catalogue gap the merge let through, or
    # stray pixels under the limit that used to ship pure black — from the
    # base, then re-gate on what is left. Only the box counts: holes in the
    # envelope's corners are never shown (see bbox_footprint).
    # Off the event loop: a 16384 px mosaic is ~800 MB to scan.
    footprint = await asyncio.to_thread(
        bbox_footprint, merged_rgb.shape[1:], src_transform, (w, s, e, n)
    )
    void = await asyncio.to_thread(nodata_fraction, merged_rgb, footprint)
    if void and fill_source is not None:
        if job:
            job.add_log(
                f"Filling {void:.1%} of the orthophoto with lower-resolution "
                f"imagery..."
            )
        if await _fill_holes_from_base(merged_rgb, src_transform, fill_source):
            filled_void = await asyncio.to_thread(
                nodata_fraction, merged_rgb, footprint
            )
            logger.info(
                f"STAC Bild: filled from base — nodata in the box {void:.2%} → "
                f"{filled_void:.3%}"
            )
            void = filled_void
    if void > MAX_NODATA_FRACTION:
        logger.error(
            f"STAC Bild: orthophoto is still {void:.1%} nodata and no base "
            f"filled it — falling back to a lower-resolution source"
        )
        if job:
            job.add_log(
                "Could not fill the orthophoto gaps — falling back to another "
                "imagery source",
                "warning",
            )
        return None

    # ------------------------------------------------------------------ #
    # 5. Warp from EPSG:3006 → WGS84 at the requested pixel dimensions
    #    This keeps the output in the same format as the WMS service so the
    #    step-7b reprojection pipeline in map_generator.py is unchanged.
    # ------------------------------------------------------------------ #
    try:
        import time as _time

        from rasterio.crs import CRS
        from rasterio.enums import Resampling
        from rasterio.transform import from_bounds
        from rasterio.warp import reproject as warp_reproject

        src_crs = CRS.from_epsg(3006)
        dst_crs = CRS.from_epsg(4326)
        dst_transform = from_bounds(w, s, e, n, width, height)
        dst_array = np.zeros((3, height, width), dtype=np.uint8)

        warp_workers = _default_workers()
        warp_start = _time.monotonic()
        logger.info(
            f"STAC Bild: warping EPSG:3006 → WGS84 (Lanczos), "
            f"target {width}×{height} px, 3 bands, {warp_workers} GDAL threads..."
        )
        if job:
            job.add_log(
                f"Warping orthophoto EPSG:3006 → WGS84 at {width}×{height} px "
                f"(Lanczos, 3 bands, {warp_workers} threads)..."
            )

        # Single multi-band reproject — GDAL parallelizes internally via
        # num_threads. Replaces the previous 3-iteration loop (one band at a
        # time on serially-awaited worker threads, ~9s/band).
        await asyncio.to_thread(
            warp_reproject,
            source=merged_rgb,
            destination=dst_array,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.lanczos,
            num_threads=warp_workers,
        )

        warp_elapsed = _time.monotonic() - warp_start
        logger.info(
            f"STAC Bild: warped 3 bands in {warp_elapsed:.1f}s "
            f"({warp_workers} GDAL threads)"
        )
        if job:
            job.add_log(
                f"Warped 3 orthophoto bands EPSG:3006 → WGS84 in "
                f"{warp_elapsed:.1f}s ({warp_workers} threads)"
            )

    except Exception as exc:
        logger.error(f"STAC Bild: EPSG:3006 → WGS84 warp failed: {exc}")
        return None

    # ------------------------------------------------------------------ #
    # 6. Encode as PNG and return
    # ------------------------------------------------------------------ #
    try:
        import time as _time

        from PIL import Image

        enc_start = _time.monotonic()
        if job:
            job.add_log(
                f"Encoding orthophoto to PNG ({width}×{height} px)..."
            )
        def _encode_png() -> bytes:
            img = Image.fromarray(dst_array.transpose(1, 2, 0))  # (H, W, 3)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        png_bytes = await asyncio.to_thread(_encode_png)
        enc_elapsed = _time.monotonic() - enc_start

        logger.info(
            f"STAC Bild: orthophoto ready — {width}×{height} px, "
            f"{len(png_bytes) / (1024 * 1024):.1f} MB, "
            f"imagery year: {newest_year}, "
            f"PNG-encode {enc_elapsed:.1f}s"
        )
        if job:
            job.add_log(
                f"Downloaded Lantmäteriet orthophoto ({newest_year} imagery, "
                f"{width}×{height} px)",
                "success",
            )
        return png_bytes

    except Exception as exc:
        logger.error(f"STAC Bild: PNG encoding failed: {exc}")
        return None
