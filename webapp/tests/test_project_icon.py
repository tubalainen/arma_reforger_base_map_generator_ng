"""
The project icon must reach the browser tab.

Before v1.20.1 there was no icon: `/favicon.ico` fell through to a 204 and the
page linked none. These tests assert presence — every icon the page links is
on disk, served as an image, and versioned like the CSS and JS — so deleting
a file, dropping a <link>, or losing the cache-buster each fails here.
"""

from __future__ import annotations

import os
import re
import struct
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

pytest.importorskip("fastapi", reason="fastapi required to serve the page")
from starlette.testclient import TestClient  # noqa: E402

ICON_LINKS = (
    "/static/favicon.ico",
    "/static/favicon.svg",
    "/static/images/apple-touch-icon.png",
)


@pytest.fixture(scope="module")
def client():
    # main resolves static/ against the working directory, as it does in the image.
    cwd = os.getcwd()
    os.chdir(WEBAPP_DIR)
    try:
        from main import app

        # No context manager: the lifespan starts cleanup threads we don't need.
        yield TestClient(app)
    finally:
        os.chdir(cwd)


def _ico_sizes(data: bytes) -> list[int]:
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind) == (0, 1), "not an ICO file"
    return sorted(struct.unpack_from("<B", data, 6 + 16 * i)[0] or 256 for i in range(count))


def test_favicon_ico_carries_the_tab_sizes():
    data = (WEBAPP_DIR / "static" / "favicon.ico").read_bytes()
    assert _ico_sizes(data) == [16, 32, 48]


def test_root_favicon_route_serves_the_icon(client):
    response = client.get("/favicon.ico")
    assert response.status_code == 200, "falls back to 204 when the file is missing"
    assert response.headers["content-type"] == "image/x-icon"
    assert response.content == (WEBAPP_DIR / "static" / "favicon.ico").read_bytes()


def test_page_links_every_icon_with_the_app_version(client):
    from config.enfusion import APP_VERSION

    html = client.get("/").text
    for href in ICON_LINKS:
        assert f'href="{href}?v={APP_VERSION}"' in html, f"{href} not linked or not versioned"


@pytest.mark.parametrize("href", ICON_LINKS)
def test_every_linked_icon_is_served_as_an_image(client, href):
    from config.enfusion import APP_VERSION

    response = client.get(f"{href}?v={APP_VERSION}")
    assert response.status_code == 200
    assert response.content == (WEBAPP_DIR / href.lstrip("/")).read_bytes()
    # nosniff is on, so a wrong type means the browser drops the icon.
    expected = "image/svg+xml" if href.endswith(".svg") else "image/"
    assert response.headers["content-type"].startswith(expected)


def test_readme_header_image_exists():
    readme_path = WEBAPP_DIR.parent / "README.md"
    if not readme_path.is_file():
        # The image copies webapp/ only; the host run is the one that checks this.
        pytest.skip("README.md is not shipped in the image")
    readme = readme_path.read_text(encoding="utf-8")
    match = re.search(r'<img src="(webapp/static/images/[^"]+)"', readme)
    assert match, "README has no header logo"
    assert (WEBAPP_DIR.parent / match.group(1)).is_file()
