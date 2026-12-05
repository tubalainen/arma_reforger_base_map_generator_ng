"""
#269: SETUP_GUIDE.md must say what world height 0 actually is for this map.

The exported heights are re-datumed before export (heightmap_generator step
5b). A coastal map keeps sea level at world 0 (#193), so the .asc is absolute.
An inland map moves its lowest land point to world 0 (#165), so the .asc is
relative to `land_datum_m`. On SE_59N_16E (inland, datum 22.371 m) the guide
said "absolute metres above sea level (sea = 0)" in three places and "World
Y=0 equals 22.4m above real sea level" in a fourth: a reader cross-checking
heights against a real map was out by 22 m.

Each case is generated from the same metadata with only the datum changed, and
the two wordings must never appear in the same document.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

# Phrases only the absolute (coastal) wording may use, and only the
# datum-relative (inland) wording may use.
ABSOLUTE_ONLY = (
    "absolute metres above sea level",
    "sea level is world **0**",
    "absolute, sea level = 0",
    "sea level (heights are absolute)",
)
RELATIVE_ONLY = (
    "relative to the land datum",
    "(lowest land)",
)


def _metadata(land_datum_m: float, coastal: bool) -> dict:
    return {
        "heightmap": {
            "dimensions": "897x897",
            "terrain_size_m": "1792x1792",
            "grid_cell_size_m": 2.0,
        },
        "elevation": {
            "source": "Sweden (1.0 m)",
            "resolution_m": 1.0,
            # The SE_59N_16E numbers from the issue.
            "min_elevation_m": -14.942,
            "max_elevation_m": 11.819,
            "land_datum_m": land_datum_m,
            "is_coastal_map": coastal,
            "absolute_min_elevation_m": -14.942 + land_datum_m,
            "absolute_max_elevation_m": 11.819 + land_datum_m,
            "dialog_height_scale": 0.03125,
        },
        "surface_masks": {
            "count": 2,
            "surfaces_present": ["grass", "gravel"],
            "coverage": {
                "recommended_default": "grass",
                "per_surface": {"grass": {"percentage": 90.0}, "gravel": {"percentage": 1.0}},
            },
        },
        "input": {"countries": ["SE"], "crs": "EPSG:3006"},
    }


def _guide(metadata: dict, tmp_path: Path) -> str:
    from services.setup_guide_generator import SetupGuideGenerator

    text = SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")
    assert len(text) > 2000, "guide suspiciously short"
    return text


@pytest.fixture
def inland(tmp_path):
    md = _metadata(22.371, coastal=False)
    assert md["elevation"]["land_datum_m"] != 0  # the inland case is in the fixture
    return _guide(md, tmp_path)


@pytest.fixture
def coastal(tmp_path):
    md = _metadata(0.0, coastal=True)
    assert md["elevation"]["land_datum_m"] == 0
    return _guide(md, tmp_path)


class TestInlandMap:
    def test_says_relative_to_the_datum_and_names_it(self, inland):
        assert "relative to the land datum" in inland
        assert "22.4 m above sea level" in inland

    @pytest.mark.parametrize("phrase", ABSOLUTE_ONLY)
    def test_never_claims_sea_level_is_world_zero(self, inland, phrase):
        assert phrase not in inland, f"inland guide still says {phrase!r} (#269)"

    def test_states_it_in_every_place_that_described_the_units(self, inland):
        """Map facts table, Quick Reference, the #142 note, Appendix B."""
        assert "| Heightmap units | **metres relative to the land datum**" in inland
        assert "(relative to the land datum; world 0 = 22.4 m above sea level)" in inland
        assert "point (22.4 m above sea level) is world **0**" in inland
        assert "World Y=0 equals:       22.4 m above sea level (lowest land)" in inland

    def test_tells_the_reader_how_to_get_real_altitude(self, inland):
        assert "Add **22.4 m**" in inland


class TestCoastalMap:
    def test_says_absolute_and_sea_level_is_zero(self, coastal):
        assert "absolute metres above sea level" in coastal
        assert "sea level is world **0**" in coastal
        assert "World Y=0 equals:       sea level (heights are absolute)" in coastal

    @pytest.mark.parametrize("phrase", RELATIVE_ONLY)
    def test_never_uses_the_inland_wording(self, coastal, phrase):
        assert phrase not in coastal, f"coastal guide says {phrase!r}"

    def test_mentions_the_carved_seabed(self, coastal):
        assert "carved seabed goes below it" in coastal


def test_the_two_wordings_never_share_a_document(inland, coastal):
    for text, forbidden in ((inland, ABSOLUTE_ONLY), (coastal, RELATIVE_ONLY)):
        assert not [p for p in forbidden if p in text]


def test_a_datum_below_sea_level_is_signed(tmp_path):
    """compute_land_datum can return a negative altitude (land below sea level)."""
    text = _guide(_metadata(-3.0, coastal=False), tmp_path)
    assert "3.0 m below sea level" in text
    assert "-3.0 m above sea level" not in text


def test_heights_in_metres_wording_is_true_for_both(inland, coastal):
    """Step 2.2 used to say the .asc holds 'absolute' metres on every map."""
    for text in (inland, coastal):
        assert "the `.asc` file already contains height values in metres" in text
        assert "the .asc already carries heights in metres" in text
