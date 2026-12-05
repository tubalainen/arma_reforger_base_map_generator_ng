"""
The chunked elevation fetchers must not depend on someone else importing
``rasterio.warp`` first (#278).

``services/elevation_service.py`` calls ``reproject`` in the "resample to the
requested size" branch of both chunked fetchers. It used to reach it as
``rasterio.warp.reproject`` while importing only ``rasterio``,
``rasterio.transform``, ``rasterio.merge`` and ``rasterio.enums``. ``import
rasterio`` does **not** load the ``warp`` submodule, so the call raised
``AttributeError`` unless some other module in the same process had already
imported it — the heightmap warp, the satellite reprojection or STAC Höjd all
do. The result:

* the first chunked fetch after a container restart lost the national DEM and
  fell back silently to Copernicus GLO-30 (30 m), and
* every later job in that process worked, which made it look intermittent.

It hits NO and DK (2000 m per axis), EE (4000 m), PL (5000 m) and FI
(10000 m) — for NO and DK, almost every map.

**These tests run in a fresh interpreter.** Every other user of
``rasterio.warp`` imports it lazily, inside a function, so whether it is loaded
in the shared pytest process depends on which tests ran first — the same order
dependence as the production bug. An in-process test would pass or fail by
test order. A subprocess is the only reliable way to reproduce the cold start.

Each behavioural test asserts two things around the call, or it proves nothing:

* **before:** ``rasterio.warp`` is absent from ``sys.modules`` — the cold start
  is real;
* **after:** it is present — the resample branch actually ran. The first draft
  of this module requested an even size that the chunks reassemble to exactly,
  so the branch was skipped and the tests passed against the unfixed code.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent

# Shared preamble: build synthetic GeoTIFF tiles and stub the per-tile fetch,
# so the real merge + resample path runs with no HTTP.
PREAMBLE = '''
import asyncio, io, sys
import numpy as np

import services.elevation_service as es

import rasterio
from rasterio.transform import from_bounds

CRS = "EPSG:25833"

def _tile(bbox, w, h, value):
    """A single-band GeoTIFF covering bbox, filled with `value`."""
    x_min, y_min, x_max, y_max = bbox
    data = np.full((1, h, w), value, dtype=np.float32)
    profile = {
        "driver": "GTiff", "width": w, "height": h, "count": 1,
        "dtype": "float32", "crs": CRS,
        "transform": from_bounds(x_min, y_min, x_max, y_max, w, h),
    }
    memfile = rasterio.MemoryFile()
    with memfile.open(**profile) as ds:
        ds.write(data)
    return memfile.read()

# 123.0 marks "national data"; the COP30 fallback would never produce it.
# The two per-tile fetchers take the tile size differently, so each gets a
# stub with its real signature.
async def _fake_wcs_1_0(endpoint, coverage_id, bbox, crs, width, height,
                        auth_params=None, format="image/tiff", **kw):
    return _tile(bbox, width, height, 123.0)

async def _fake_wcs_2_0(endpoint, coverage_id, bbox, crs,
                        axis_labels=("E", "N"), width=None, height=None,
                        auth_params=None, supports_scalesize=True, **kw):
    return _tile(bbox, width, height, 123.0)

es.fetch_elevation_wcs_1_0 = _fake_wcs_1_0
es.fetch_elevation_wcs_2_0 = _fake_wcs_2_0

# 4000 x 4000 m against a 2000 m limit -> 2x2 tiles, like a Norwegian map.
BBOX = (0.0, 0.0, 4000.0, 4000.0)
# The resample branch only runs when the merged mosaic differs from the
# requested size. Chunks are sized int(WANT * 2000 / 4000) each, so an EVEN
# size reassembles exactly (2 x 512 = 1024) and skips the branch entirely —
# the first version of this test did that and passed against the unfixed code.
# An odd size cannot: 2 x int(1023 / 2) = 1022 != 1023.
WANT_W, WANT_H = 1023, 1023
'''

CHECK_PRECONDITION = '''
assert "rasterio.warp" not in sys.modules, (
    "rasterio.warp is already imported in this fresh interpreter, so this test "
    "cannot reproduce the cold-start failure and would pass vacuously"
)
'''

VERIFY = '''
# Presence: prove the resample branch actually ran. Nothing on the path before
# it imports rasterio.warp (asserted above, and merge() does not either), and
# the branch itself must — so if warp is still absent, the branch was skipped
# and every assertion below is about the wrong code.
assert "rasterio.warp" in sys.modules, (
    "the resample branch never ran — the fixture reassembles to exactly the "
    "requested size, so this test cannot see #278"
)
assert out is not None and len(out) > 0, "fetcher returned nothing"
with rasterio.MemoryFile(out) as mem, mem.open() as ds:
    assert (ds.width, ds.height) == (WANT_W, WANT_H), (
        f"expected the requested {WANT_W}x{WANT_H}, got {ds.width}x{ds.height}"
    )
    band = ds.read(1)
    # National data, not the 30 m fallback.
    assert abs(float(band.mean()) - 123.0) < 0.5, (
        f"resampled data is not the national tile values: mean {band.mean()}"
    )
print("OK")
'''


def _run(script: str) -> subprocess.CompletedProcess:
    """Run a script in a fresh interpreter with webapp/ importable."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=str(WEBAPP_DIR),
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestColdStartPrecondition:
    """Without this, the tests below would prove nothing."""

    def test_importing_elevation_service_does_not_import_rasterio_warp(self):
        r = _run('''
            import sys
            import services.elevation_service  # noqa: F401
            assert "rasterio.warp" not in sys.modules, (
                "something now imports rasterio.warp at module scope — if that is "
                "deliberate, this whole test module is obsolete; if not, the cold "
                "start is still unguarded"
            )
            print("OK")
        ''')
        assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"

    def test_rasterio_alone_has_no_warp_attribute(self):
        """The language-level fact the bug rested on."""
        r = _run('''
            import rasterio, rasterio.merge, rasterio.transform, rasterio.enums
            assert not hasattr(rasterio, "warp"), (
                "rasterio now exposes .warp without an explicit import; the "
                "original bug would be unreproducible"
            )
            print("OK")
        ''')
        assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


class TestChunkedFetchResamplesInAFreshInterpreter:

    def test_wcs_1_0_chunked_returns_national_data(self):
        call = textwrap.dedent('''
            out = asyncio.run(es.fetch_elevation_wcs_1_0_chunked(
                endpoint="https://example.invalid/wcs",
                coverage_id="dtm",
                bbox=BBOX,
                crs=CRS,
                width=WANT_W,
                height=WANT_H,
                max_area_m=2000,
                resolution_m=1.0,
            ))
        ''')
        r = _run(PREAMBLE + CHECK_PRECONDITION + call + VERIFY)
        assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
        assert "OK" in r.stdout

    def test_wcs_2_0_chunked_returns_national_data(self):
        call = textwrap.dedent('''
            out = asyncio.run(es.fetch_elevation_wcs_2_0_chunked(
                endpoint="https://example.invalid/wcs",
                coverage_id="dtm",
                bbox=BBOX,
                crs=CRS,
                width=WANT_W,
                height=WANT_H,
                max_area_m=2000,
                resolution_m=1.0,
            ))
        ''')
        r = _run(PREAMBLE + CHECK_PRECONDITION + call + VERIFY)
        assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
        assert "OK" in r.stdout


class TestNoAttributeStyleWarpUse:
    """Cheap source guard: the pattern that caused #278 must not come back."""

    def test_elevation_service_never_reaches_rasterio_warp_as_an_attribute(self):
        src = (WEBAPP_DIR / "services" / "elevation_service.py").read_text(
            encoding="utf-8")
        # presence first: the file must actually use reproject, or this is vacuous
        assert "reproject(" in src
        offenders = [
            line.strip()
            for line in src.splitlines()
            if "rasterio.warp." in line and not line.strip().startswith("#")
        ]
        assert offenders == [], (
            "use `from rasterio.warp import ...` instead: " + repr(offenders)
        )
