"""Draw one huge polygon in a child process (#418).

Pillow fills a polygon in one C call that holds the GIL, and its cost grows
with edges x rows: Vänern's outline on a Hammarö map (409 313 vertices, a
3000-row mask) took 10.4 s in a single ``ImageDraw.polygon`` call. Run from a
worker thread, that still kept the web server's event loop off the GIL for the
whole call, and ``/status`` stopped answering. A child process has its own
GIL, and the same Pillow call there gives the same bytes.

Only rings big enough to stall are sent out (``OFFLOAD_MIN_WORK``); anything
that goes wrong in the child falls back to drawing in this process, as before.
This module imports nothing heavy, so the child starts quickly.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# edges x raster rows above which a polygon is drawn in a child process.
# Measured: 409 313 x 3000 = 1.2e9 took 10.4 s, so 3e8 is about 2.5 s; a
# spawned child costs well under a second.
OFFLOAD_MIN_WORK = 3e8


def _draw(mode: str, size: tuple[int, int], data: bytes, pixels: list, fill: int) -> bytes:
    """Child-process side: the very same ImageDraw.polygon call."""
    from PIL import Image, ImageDraw

    img = Image.frombytes(mode, size, data)
    ImageDraw.Draw(img).polygon(pixels, fill=fill)
    return img.tobytes()


def draw_polygon(img, pixels: list, fill: int):
    """``ImageDraw.Draw(img).polygon(pixels, fill=fill)``, in a child process
    when the polygon is big enough to hold the GIL for seconds. Returns the
    image drawn on (``img`` itself when drawn here)."""
    if len(pixels) * img.size[1] >= OFFLOAD_MIN_WORK:
        try:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            from PIL import Image

            # spawn: forking a process that runs threads is unsafe.
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                data = pool.submit(
                    _draw, img.mode, img.size, img.tobytes(), pixels, fill,
                ).result()
            return Image.frombytes(img.mode, img.size, data)
        except Exception as exc:  # noqa: BLE001 - drawing here is always possible
            logger.warning(
                f"Drawing a {len(pixels)}-vertex polygon in a child process "
                f"failed ({type(exc).__name__}: {exc}); drawing it here"
            )
    from PIL import ImageDraw

    ImageDraw.Draw(img).polygon(pixels, fill=fill)
    return img
