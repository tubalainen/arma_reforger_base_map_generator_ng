"""
What the five-surfaces-per-block limit cost a map (#394 C2).

``block_saturation`` used to carry only the count left after the merge, which
is about zero on every map, so it could not show what a new surface did to
the limit. It now also carries the blocks over the limit before the merge and
how many blocks each surface was taken out of.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.surface_mask_generator import (  # noqa: E402
    auto_merge_violations,
    check_block_saturation,
    generate_surface_masks,
)


def _seven_in_one_block():
    """Seven surfaces in block (0, 0), at strengths 250, 240, ... 190."""
    masks = {}
    for i, name in enumerate(("grass", "a", "b", "c", "d", "e", "f")):
        m = np.zeros((64, 64), dtype=np.uint8)
        m[i * 4:i * 4 + 4, 0:4] = 250 - 10 * i
        masks[name] = m
    return masks


def test_auto_merge_counts_what_it_takes_out():
    masks = _seven_in_one_block()
    assert check_block_saturation(masks)["violations"] == 1  # presence
    merged: dict[str, int] = {}
    auto_merge_violations(masks, default_surface="grass", merged=merged)
    # One pass takes the weakest surface out of the block.
    assert merged == {"f": 1}
    auto_merge_violations(masks, default_surface="grass", merged=merged)
    assert merged == {"f": 1, "e": 1}
    assert check_block_saturation(masks)["violations"] == 0


def test_auto_merge_without_a_tally_still_works():
    masks = _seven_in_one_block()
    auto_merge_violations(masks, default_surface="grass")
    assert masks["f"].max() == 0


BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160


def _rect(c0, r0, c1, r1, props):
    def lng(c):
        return BOUNDS[0] + c / W * (BOUNDS[2] - BOUNDS[0])

    def lat(r):
        return BOUNDS[3] - r / H * (BOUNDS[3] - BOUNDS[1])

    ring = [[lng(c0), lat(r0)], [lng(c1), lat(r0)], [lng(c1), lat(r1)],
            [lng(c0), lat(r1)], [lng(c0), lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def test_generator_reports_the_limit_before_and_after(tmp_path):
    """Seven land covers in one 32 x 32 block: the result says how many
    blocks were over the limit before the merge and what was taken out."""
    # (No meadow strip: since #543 a mapped meadow paints the fell surface, so
    # it would not add one. A pine strip takes its place.)
    types = ("farmland", None, "bare_rock", "beach", "fell")
    land_use = [_rect(3 + 6 * i, 3, 7 + 6 * i, 29, {"type": t}) for i, t in enumerate(types) if t]
    forests = [_rect(9, 3, 13, 29, {"type": "forest", "leaf_type": "needleleaved"}),
               _rect(3, 40, 29, 60, {"type": "heath", "leaf_type": ""}),
               _rect(33, 3, 60, 29, {"type": "forest", "leaf_type": "broadleaved"})]
    data = {"roads": _fc([]), "water": _fc([]), "forests": _fc(forests),
            "land_use": _fc(land_use), "buildings": _fc([])}
    result = generate_surface_masks(
        elevation=np.full((H + 1, W + 1), 50.0, dtype=np.float32), osm_data=data,
        bounds=BOUNDS, cell_size_m=2.0, output_dir=tmp_path, country_code="SE",
        grass_variety=False, heightmap_dimensions=(W, H),
    )
    sat = result["block_saturation"]
    assert sat["violations_before_merge"] >= 1
    assert sat["violations"] == 0
    assert sum(sat["merged_by_surface"].values()) >= sat["violations_before_merge"]
    assert "grass" not in sat["merged_by_surface"]
