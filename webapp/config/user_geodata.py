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
# Owner answer 4 on #510 (2026-12-15): "Berg i dagen" (bare rock) from the
# same table. Measured in the owner's download: 105,763 polygons.
BERG_I_DAGEN_OBJEKTTYPNR = 1571
BLOCKIG_SRS_ID = 3006               # SWEREF 99 TM
BLOCKIG_CRS = "EPSG:3006"

# The small cache built from the source once, rebuilt when the source's size
# or modification time changes (a newer download). A hidden folder of
# OUTPUT_DIR: the job sweep only touches names that are job IDs.
BLOCKIG_CACHE_DIRNAME = ".user_geodata_cache"
BLOCKIG_CACHE_NAME = "blockig_mark.sqlite"
# Bump when the cache layout changes: an old cache is then rebuilt.
BLOCKIG_CACHE_VERSION = 2          # 2: Berg i dagen too, a typ column

# Only Swedish maps open the file at all.
BLOCKIG_COUNTRY = "SE"


# --- Point sources (forest decoration phase 3, 2026-12-15) -------------------
#
# Single points from Lantmäteriet's Topografi products, read the same way as
# Blockig mark: an operator-supplied file, a small cache, never fatal.
#
# Measured in the owner's Topografi 50 Sverige download (2026-12-15, every
# point table listed): there is NO boulder point type ("stort block",
# "flyttblock") in any T50 table. Lantmäteriet's product description of
# Topografi 10 (v1.17, an archived 2024 copy) lists none either and gives its
# land theme no markframkomlighet: to be confirmed on the owner's T10
# delivery by listing its tables. Springs are in both: naturvardspunkt, objekttyp 5803
# "Övrigt naturobjekt" with ovrigt_naturobjektstyp "Källa" (T50: 3 in Sweden;
# only "well-known, named springs" are mapped).
#
# Which product: Topografi 10 when its files are present, else Topografi 50,
# decided per source (a T10 file without the table does not shadow T50). The
# T10 download goes in the subfolder TOPOGRAFI10_DIRNAME of USER_GEODATA_DIR;
# its file names are not documented, so they are matched by a pattern and every
# matching file (several extracts) is read. A file in another CRS (a local
# SWEREF 99 zone) is reprojected to SWEREF 99 TM.

from dataclasses import dataclass, field  # noqa: E402

TOPOGRAFI10_DIRNAME = "topografi10"


@dataclass(frozen=True)
class PointTable:
    product: str                     # "Topografi 10" | "Topografi 50"
    # Glob patterns relative to USER_GEODATA_DIR (case-insensitive); a .zip
    # is opened and its .gpkg read.
    file_patterns: tuple[str, ...]
    table: str
    type_column: str
    type_value: int
    subtype_column: str | None = None
    subtype_values: tuple[str, ...] = field(default_factory=tuple)
    # A numeric column carried with each point (a mast's height), or None.
    value_column: str | None = None


_T10 = TOPOGRAFI10_DIRNAME + "/"

# name -> the tables to try, first that is present wins. An empty tuple: no
# source (the rule decides alone).
POINT_SOURCES: dict[str, tuple[PointTable, ...]] = {
    "spring": (
        PointTable("Topografi 10", (_T10 + "naturvard*.gpkg", _T10 + "naturvard*.zip"),
                   "naturvardspunkt", "objekttypnr", 5803,
                   "ovrigt_naturobjektstyp", ("Källa", "källa")),
        PointTable("Topografi 50", ("naturvard_sverige.gpkg", "naturvard_sverige.zip"),
                   "naturvardspunkt", "objekttypnr", 5803,
                   "ovrigt_naturobjektstyp", ("Källa", "källa")),
    ),
    # No Lantmäteriet product holds single boulders (see above). Rock groups
    # come from OSM natural=stone and from the rule (config.stones). When a
    # source turns up, add its table here; nothing else changes.
    "boulder": (),
    # #629: masts, where OpenStreetMap has none mapped. Topografi 50 theme
    # Byggnadsverk, table byggnadsanlaggningspunkt, objekttypnr 2019 "Mast".
    # Measured in the owner's download (file date 2026-12-15): 12,777 masts;
    # the table's only attributes are hojd and rotation. hojd is set on 126,
    # of which 125 are 0 and one is 42 (m); rotation is 0.0 on all. So nothing
    # in the data separates one kind of mast from another, and the height is
    # in practice unknown. Lantmäteriet's product description (Tema
    # Byggnadsverk, Topografi 50 Nedladdning, vektor, product version 2022.01,
    # read 2026-12-19 from an archived copy; the 2026.05 page could not be
    # fetched): Mast is "redovisas för tele-, radio-, TV-master som är minst
    # ca 25 m höga. Där flera master står tätt redovisas ett urval"; hojd is
    # "höjd över mark", "Inga värden inlagda än". So the class is telecom,
    # radio and TV masts only: no lighting or measurement masts to sort out.
    # Only Topografi 50: the table name in a Topografi 10 delivery has not
    # been seen.
    "mast": (
        PointTable("Topografi 50", ("byggnadsverk_sverige.gpkg", "byggnadsverk_sverige.zip"),
                   "byggnadsanlaggningspunkt", "objekttypnr", 2019,
                   value_column="hojd"),
    ),
    # #765: road barriers. Theme Kommunikation (the file the trails of #635
    # are read from), table vagpunkt, objekttypnr 2203 "Väghinder", whose
    # vaghindertyp is always "Låst grind eller bom". Measured in the owner's
    # download: 52,542; rotation is the road's direction, counter-clockwise
    # from north (config.bar_gates).
    "bar_gate": (
        PointTable("Topografi 50", ("kommunikation_sverige.gpkg", "kommunikation_sverige.zip"),
                   "vagpunkt", "objekttypnr", 2203,
                   value_column="rotation"),
    ),
}

# An OSM mast this near a Lantmäteriet mast is the same mast (feature-mapping
# plan; measured on SE_59N_15E's surroundings: the two sources agree to ~10 m).
LM_MAST_SAME_AS_OSM_M = 30.0

POINT_CACHE_VERSION = 2            # 2: a value column (#629)
POINT_SRS_ID = 3006
