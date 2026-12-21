"""#721: a map with sea gets the shore-map step; an inland map does not.

The package carries no ocean or shore material and no shore map, so without
the step the sea shows no waves against the shore.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_setup_guide_datum import _guide, _metadata


@pytest.mark.parametrize("coastal", [True, False])
def test_shore_step_only_on_a_map_with_sea(coastal: bool, tmp_path: Path) -> None:
    text = _guide(_metadata(0.0 if coastal else 40.0, coastal), tmp_path)
    present = "#### Sea and shore" in text
    assert present is coastal
    if coastal:
        section = text.split("#### Sea and shore", 1)[1].split("### Step 6.3", 1)[0]
        for needed in (
            "Shore simulation",
            "Terrains/Common/Water/Ocean/Simulation/ShoreSim_base.emat",
            "Build Shore map",
            "File > Save World",
            "Terrains/Common/Water/Ocean/ocean.emat",
            "Terrains/Common/Water/Ocean/Simulation/oceanSimIsland.emat",
            "The shore simulation is required",
            'ShoreSimulation "{FF44213235FE9E4C}',
            "importer (v0.11.0 or later)",
        ):
            assert needed in section, needed


def test_shore_section_sits_inside_step_6_2(tmp_path: Path) -> None:
    text = _guide(_metadata(0.0, True), tmp_path)
    assert text.index("### Step 6.2") < text.index("#### Sea and shore") < text.index("### Step 6.3")

