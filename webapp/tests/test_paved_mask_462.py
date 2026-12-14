"""Issue #462: paved_mask.png, the airfield's paved ground for the colour map's alpha.

The base game's runway concrete and edge-line materials draw only where the
terrain colour map's alpha is low (UseAlphaMulSatmap 1 / AlphaMulSatmap 0);
Everon's is 0 over exactly the paved runway. The importer reads this mask to
write that alpha. Presence first, then geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import box

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.paved_mask import PAVED_MASK_FILE, mask_size, rasterise, write_paved_mask  # noqa: E402
from tests.test_runway_borders_462 import _generator  # noqa: E402


def test_a_rectangle_lands_where_it_is_row_0_north(tmp_path):
    # 40 m x 100 m runway at x 480-520, z 200-300 on a 1000 x 800 m terrain.
    info = write_paved_mask(box(480, 200, 520, 300), 1000.0, 800.0, tmp_path)
    arr = np.array(Image.open(tmp_path / PAVED_MASK_FILE))
    assert arr.shape == (800, 1000) and info["dimensions"] == {"x": 1000, "z": 800}
    assert arr.dtype == np.uint8
    full = np.argwhere(arr == 255)
    # Every pixel whose centre is inside is fully paved; z 200-300 counted from
    # the north edge (800): rows 500-599.
    assert (full[:, 1].min(), full[:, 1].max()) == (480, 519)
    assert (full[:, 0].min(), full[:, 0].max()) == (500, 599)
    assert (arr == 255).sum() == 40 * 100
    # The edge is soft and sits out past the outline (half-way 0.4 m out, at
    # x 479.6): the pixel whose centre is 0.1 m beyond that is 40 % paved, the
    # next one out nothing.
    assert arr[550, 479] == arr[550, 520] == round(255 * 0.4)
    assert arr[550, 478] == arr[550, 521] == 0
    assert info["paved_m2"] == 4000


def _importer_alpha(arr, x, z, depth_m, px=1.0):
    """What the importer writes (colour::paved_alpha): 255 less the mask,
    sampled bilinearly at (x, z), row 0 north."""
    rows, cols = arr.shape
    r, c = (depth_m - z) / px - 0.5, x / px - 0.5
    r0, c0 = int(np.floor(r)), int(np.floor(c))
    fr, fc = r - r0, c - c0
    m = arr.astype(float)
    v = (m[r0, c0] * (1 - fc) * (1 - fr) + m[r0, c0 + 1] * fc * (1 - fr)
         + m[r0 + 1, c0] * (1 - fc) * fr + m[r0 + 1, c0 + 1] * fc * fr)
    return 255.0 - v


def test_the_white_line_sits_on_alpha_as_low_as_everons_on_a_diagonal_runway():
    # A 45 m runway at 27 degrees to the grid, like ESOK's. Everon's alpha is
    # 0 at 1 m inside its concrete edge and at most 25 at 0.55 m inside (the
    # white line's outer edge); a hard 1 m raster left up to 96 there.
    from shapely import affinity
    from shapely.geometry import LineString

    centre = affinity.rotate(LineString([(500, 100), (500, 900)]), 27, origin=(500, 500))
    paved = centre.buffer(22.5, cap_style="flat")
    arr = rasterise(paved, 1000.0, 1000.0)
    ux, uz = np.subtract(centre.coords[1], centre.coords[0]) / centre.length
    nx, nz = -uz, ux
    for t in np.linspace(0.2, 0.8, 97):
        cx, cz = centre.interpolate(t, normalized=True).coords[0]
        for side in (1, -1):
            inner = _importer_alpha(arr, cx + side * 21.5 * nx, cz + side * 21.5 * nz, 1000.0)
            outer = _importer_alpha(arr, cx + side * 21.95 * nx, cz + side * 21.95 * nz, 1000.0)
            assert inner <= 5.0 and outer <= 25.0, (t, side, inner, outer)


def test_a_big_terrain_is_capped_not_blown_up():
    assert mask_size(5376, 5376) == (5376, 5376)
    assert mask_size(20480, 10240) == (8192, 8192)
    assert mask_size(10.5, 3) == (11, 3)


def test_nothing_paved_is_all_zero():
    assert not rasterise(None, 64, 64).any()


def test_a_mapped_runway_writes_its_mask(tmp_path):
    gen = _generator([(7, "runway", [(700.0, 400.0), (700.0, 1500.0)], 40),
                      (8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)])
    gen.generate_all(tmp_path)
    info = gen.paved_mask_info
    assert info and (tmp_path / PAVED_MASK_FILE).exists()
    arr = np.array(Image.open(tmp_path / PAVED_MASK_FILE))
    n = info["dimensions"]["x"]
    assert arr.shape == (info["dimensions"]["z"], n)
    # The runway centre (700, 950) is paved, its shoulder 30 m out is not.
    row = lambda z: int(gen.terrain_depth - z)                   # noqa: E731
    assert arr[row(950), 700] == 255 and arr[row(950), 670] == 0
    # The taxiway (z 900, x 720-900, 20 m wide) is paved too.
    assert arr[row(900), 850] == 255 and arr[row(925), 850] == 0
    # About runway + taxiway: 40 x 1100 + 20 x 180.
    assert 44000 + 3000 < (arr == 255).sum() < 44000 + 5000


def test_no_airfield_no_mask(tmp_path):
    gen = _generator([])
    gen.generate_all(tmp_path)
    assert gen.paved_mask_info is None
    assert not (tmp_path / PAVED_MASK_FILE).exists()


def test_the_manifest_names_the_mask_only_when_there_is_one():
    from services.import_manifest import build_import_manifest

    meta = {"paved_mask": {"file": PAVED_MASK_FILE, "dimensions": {"x": 10, "z": 10},
                           "metres_per_pixel": {"x": 1.0, "z": 1.0}, "paved_m2": 40}}
    m = build_import_manifest("M", meta)
    assert m["paved"]["mask"] == "Sourcefiles/paved_mask.png"
    assert m["paved"]["dimensions"] == {"x": 10, "z": 10} and m["paved"]["row_0"] == "north"
    assert build_import_manifest("M", {})["paved"] is None


def test_the_export_moves_it_to_sourcefiles():
    import inspect

    from services import export_service
    assert '"paved_mask.png"' in inspect.getsource(export_service)
