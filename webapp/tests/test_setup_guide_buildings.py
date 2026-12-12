"""
SETUP_GUIDE Step 6.3's building table must state the #214 size classes.

#292 made `building=yes` (and `house`/`residential`) pick a prefab by footprint
from `config.buildings.BUILDING_SIZE_CLASSES`. The guide still said
`yes` -> `House_Village_E_1I01` only. The rows are now generated from that table,
and the size cuts are found by bisecting `select_building_prefab` itself, so
these tests check the guide against the selector, not against typed numbers.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.buildings import BUILDING_SIZE_CLASSES, select_building_prefab  # noqa: E402
from services.setup_guide_generator import (  # noqa: E402
    BUILDING_SIZE_CLASS_TAGS,
    SetupGuideGenerator,
    building_size_cuts,
)


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".et")


@pytest.fixture(scope="module")
def table() -> str:
    text = SetupGuideGenerator("T", {})._phase_vegetation_water()
    start = text.index("| OSM building type")
    return text[start:text.index("\n\n", start)]


def _row(table: str, tag: str) -> str:
    rows = [line for line in table.splitlines() if line.startswith(f"| {tag}")]
    assert len(rows) == 1, f"expected one row for {tag}, got {rows}"
    return rows[0]


def test_every_size_class_has_a_row_label():
    assert BUILDING_SIZE_CLASSES, "no size classes to document"
    assert set(BUILDING_SIZE_CLASSES) <= set(BUILDING_SIZE_CLASS_TAGS)


def test_generic_row_names_shed_village_and_town(table):
    ladder = BUILDING_SIZE_CLASSES["Building_Generic"]
    assert len(ladder) == 3  # shed, village house, town house
    row = _row(table, "`yes`")
    positions = [row.index(f"`{_name(p)}`") for p in ladder]
    assert positions == sorted(positions), "smallest prefab first"
    assert "`Shed_01` under ~" in row
    assert "`House_Town_E_2I01` from ~" in row


def test_house_and_residential_never_show_a_shed(table):
    for tag in ("`house`", "`residential`"):
        row = _row(table, tag)
        assert "`House_Village_E_1I01`" in row and "`House_Town_E_2I01`" in row
        assert "Shed_01" not in row


@pytest.mark.parametrize("category", sorted(BUILDING_SIZE_CLASSES))
def test_quoted_cuts_are_where_the_selector_switches(category, table):
    cuts = building_size_cuts(category)
    assert len(cuts) == len(BUILDING_SIZE_CLASSES[category]) - 1
    for small, large, cut in cuts:
        assert select_building_prefab(category, cut * 0.99) == small
        assert select_building_prefab(category, cut * 1.01) == large

    row = _row(table, BUILDING_SIZE_CLASS_TAGS[category].split(" ")[0])
    quoted = [int(n) for n in re.findall(r"~(\d+)", row)]
    assert quoted, "no size quoted"
    assert set(quoted) == {round(cut) for _, _, cut in cuts}


def test_old_fallback_line_is_gone(table):
    assert "`House_Village_E_1I01` (fallback)" not in table


def test_public_buildings_and_the_farmhouse_have_their_own_rows(table):
    """#388: the guide names the prefab each type now gets, from the table
    the extractor reads."""
    from config.buildings import BUILDING_TYPE_CATEGORY, KNOWN_BUILDING_PREFABS

    for tag in ("school", "hospital", "fire_station", "farm"):
        prefab = _name(KNOWN_BUILDING_PREFABS[BUILDING_TYPE_CATEGORY[tag]])
        rows = [line for line in table.splitlines() if f"`{tag}`" in line]
        assert len(rows) == 1, (tag, rows)
        assert f"`{prefab}`" in rows[0], (tag, rows[0])
    shop = _row(table, "`commercial`")
    assert "school" not in shop and "hospital" not in shop
    farm = next(line for line in table.splitlines() if "`farm`" in line)
    assert "Barn" not in farm
