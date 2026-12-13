"""#418: a huge polygon is drawn in a child process, so the Pillow call that
holds the GIL for seconds cannot stall the web server; the pixels must be the
very ones an in-process draw gives, and a failing child must not lose them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.utils import pil_offload  # noqa: E402
from services.utils.rasterize import rasterize_features_to_mask  # noqa: E402


def _ring(n: int = 4000, seed: int = 418) -> list[tuple[int, int]]:
    """A ragged outline that runs far off a 200 x 150 raster and back."""
    rng = np.random.default_rng(seed)
    angle = np.sort(rng.uniform(0, 2 * np.pi, n))
    radius = rng.uniform(40, 400, n)
    return [
        (int(100 + r * np.cos(a)), int(75 + r * np.sin(a)))
        for a, r in zip(angle, radius)
    ]


def _here(img, pixels, fill):
    ImageDraw.Draw(img).polygon(pixels, fill=fill)
    return img


class TestDrawPolygon:
    def test_child_process_gives_the_same_pixels(self, monkeypatch):
        monkeypatch.setattr(pil_offload, "OFFLOAD_MIN_WORK", 0)
        ring = _ring()
        hole = [(90, 60), (120, 60), (120, 90), (90, 90)]
        base = Image.new("L", (200, 150), 0)
        expected = _here(_here(base.copy(), ring, 255), hole, 0)

        drawn = pil_offload.draw_polygon(base.copy(), ring, 255)
        drawn = pil_offload.draw_polygon(drawn, hole, 0)  # onto a drawn image
        assert drawn.tobytes() == expected.tobytes()
        assert np.array(drawn).any()

    def test_a_failing_child_falls_back_to_drawing_here(self, monkeypatch):
        import concurrent.futures

        class Broken:
            def __init__(self, *a, **kw):
                raise OSError("no processes here")

        monkeypatch.setattr(pil_offload, "OFFLOAD_MIN_WORK", 0)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Broken)
        ring = _ring()
        expected = _here(Image.new("L", (200, 150), 0), ring, 255)
        drawn = pil_offload.draw_polygon(Image.new("L", (200, 150), 0), ring, 255)
        assert drawn.tobytes() == expected.tobytes()

    def test_small_polygons_stay_in_process(self, monkeypatch):
        import concurrent.futures

        def boom(*a, **kw):
            raise AssertionError("a small polygon must not start a process")

        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", boom)
        img = Image.new("L", (200, 150), 0)
        assert pil_offload.draw_polygon(img, [(1, 1), (50, 1), (50, 50)], 255) is img


class TestRasterizeUsesIt:
    def test_mask_is_unchanged_when_the_lake_goes_to_a_child(self, monkeypatch):
        west, south, east, north = 13.0, 59.0, 13.2, 59.1
        rng = np.random.default_rng(7)
        angle = np.sort(rng.uniform(0, 2 * np.pi, 3000))
        radius = rng.uniform(0.03, 0.4, 3000)
        outer = [[13.1 + r * np.cos(a), 59.05 + r * np.sin(a) / 2] for a, r in zip(angle, radius)]
        outer.append(outer[0])
        island = [[13.09, 59.04], [13.11, 59.04], [13.11, 59.06], [13.09, 59.06], [13.09, 59.04]]
        lake = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [outer, island]},
        }]}
        here = rasterize_features_to_mask(lake, 300, 200, (west, south, east, north))
        monkeypatch.setattr(pil_offload, "OFFLOAD_MIN_WORK", 0)
        child = rasterize_features_to_mask(lake, 300, 200, (west, south, east, north))
        assert here.any() and (here == child).all()
