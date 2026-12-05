"""
Text that carries non-ASCII must be read and written as UTF-8.

Without an explicit encoding, open() uses the platform's locale encoding. The
image runs Linux, where that is UTF-8. A Windows host defaults to cp1252,
which caused two bugs:
- every em-dash on the served page came out as mojibake;
- a road name such as "Łódzka" made the road CSV write raise, because cp1252
  cannot encode "Ł". Swedish names were written in cp1252 instead of UTF-8.

These tests can only fail on a host whose locale encoding is not UTF-8. The
image passes them either way, so the host run is the one with signal.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

EM_DASH = "—"
NAMES = ("ulica Łódzka", "Östra Storgatan")  # Łódzka is not in cp1252


def test_index_page_keeps_its_em_dashes():
    pytest.importorskip("fastapi", reason="fastapi required to serve the page")
    from starlette.testclient import TestClient

    source = (WEBAPP_DIR / "static" / "index.html").read_text(encoding="utf-8")
    assert EM_DASH in source, "index.html has no em-dash left to test with"

    cwd = os.getcwd()
    os.chdir(WEBAPP_DIR)  # main resolves static/ against the working directory
    try:
        from main import app

        html = TestClient(app).get("/").text
    finally:
        os.chdir(cwd)

    assert html.count(EM_DASH) == source.count(EM_DASH)
    assert "â€" not in html, "em-dash decoded as cp1252"


def test_road_csvs_are_utf8_with_names_cp1252_cannot_encode(tmp_path):
    from services.map_generator import step_process_roads

    osm_data = {"roads": {"type": "FeatureCollection", "features": [
        {
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [[19.45, 51.76], [19.46, 51.77], [19.47, 51.78]]},
            "properties": {"osm_id": 2000 + i, "highway": "primary", "name": name},
        }
        for i, name in enumerate(NAMES)
    ]}}

    result = step_process_roads(osm_data, "PL", tmp_path)
    assert {r["name"] for r in result["roads"]} == set(NAMES), "roads were filtered out"

    for csv_name in ("roads_splines.csv", "roads_reference.csv"):
        text = (tmp_path / csv_name).read_bytes().decode("utf-8")
        for name in NAMES:
            assert name in text, f"{name!r} missing from {csv_name}"
