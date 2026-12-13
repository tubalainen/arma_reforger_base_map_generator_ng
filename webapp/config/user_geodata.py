"""Geodata the operator supplies by hand: files the app may not bundle (#422).

One folder, set by ``USER_GEODATA_DIR`` and mounted into the container. The app
looks in it for the files it knows by name. Unset means every such source is
off. The folder is only read; the small caches built from it live under
``OUTPUT_DIR`` (the folder may be mounted read-only).

First source: Lantmäteriet Topografi 50 Nedladdning, vektor, the Sverige
GeoPackage ``mark_sverige.gpkg`` (or the ``mark_sverige.zip`` it is downloaded
as), from Geotorget by hand. Licence CC0. Only its ``Blockig mark`` polygons
(table ``markframkomlighet``, objekttypnr 1573) are used: a zone of dense
stones. Measured in the owner's download (file date 2026-10-16): 19,700
polygons, 1,566 km2, coverage patchy (none in Skåne, none north of Kiruna).
"""

import os
from pathlib import Path


def user_geodata_dir() -> Path | None:
    """The folder, or None when ``USER_GEODATA_DIR`` is unset or blank.

    Read at call time: the environment of a test or a reloaded config is the
    one that counts (see the note in config/lantmateriet.py)."""
    value = os.getenv("USER_GEODATA_DIR", "").strip()
    return Path(value) if value else None


# The two names the Geotorget download arrives as. When both are present the
# GeoPackage wins (no extraction).
BLOCKIG_GPKG_NAME = "mark_sverige.gpkg"
BLOCKIG_ZIP_NAME = "mark_sverige.zip"

# Inside the GeoPackage.
BLOCKIG_TABLE = "markframkomlighet"
BLOCKIG_TYPE_COLUMN = "objekttypnr"
BLOCKIG_OBJEKTTYPNR = 1573          # "Blockig mark"
BLOCKIG_SRS_ID = 3006               # SWEREF 99 TM
BLOCKIG_CRS = "EPSG:3006"

# The small cache built from the source once, rebuilt when the source's size
# or modification time changes (a newer download). A hidden folder of
# OUTPUT_DIR: the job sweep only touches names that are job IDs.
BLOCKIG_CACHE_DIRNAME = ".user_geodata_cache"
BLOCKIG_CACHE_NAME = "blockig_mark.sqlite"
# Bump when the cache layout changes: an old cache is then rebuilt.
BLOCKIG_CACHE_VERSION = 1

# Only Swedish maps open the file at all.
BLOCKIG_COUNTRY = "SE"
