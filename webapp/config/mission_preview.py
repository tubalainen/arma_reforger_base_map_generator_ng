"""
The scenario's preview picture (#658), measured from game 1.9 (data paks and
``resourceDatabase.rdb``); the code is ``services/mission_preview.py``.
"""

from __future__ import annotations

# 16:9 like the vanilla loading screens (1920x1080, 1024x576); half of
# 1920x1080 keeps the uncompressed file at 3.5 MB.
PREVIEW_SIZE = (1280, 720)
# Where vanilla keeps its mission thumbnails.
PREVIEW_DIR = "UI/Textures/MissionThumbnails"
# Tried in this order, in the job's output folder (before the export moves
# them to Sourcefiles/).
PREVIEW_SOURCES = ("satellite_map.png", "colour_map.png")

# The mission header fields that name a picture: every vanilla header
# (21_GM_Eden, 23_Campaign, CAH_Castle, Scenario01_Intro) sets all three.
# Unset, SCR_MissionHeader.c falls back to {6CFADAEE9287D1D2}
# UI/Textures/WorldSelection/Default.edds for the icon (that GUID's file is
# now MissionThumbnails/Default.edds) and placeholder_1.edds for the others.
MISSION_IMAGE_FIELDS = ("m_sIcon", "m_sLoadingScreen", "m_sPreviewImage")

# Workbench's own preset per platform for a registered .tif without a name
# suffix (from a .edds.meta Workbench 1.9 wrote), as (platform, path, GUID);
# tests/test_vanilla_resources.py checks them against the game rdb.
TEXTURE_PRESETS = tuple(
    (platform, f"Configs/System/ResourceTypes/{platform}/TextureUnspecified.conf", guid)
    for platform, guid in (
        ("PC", "DC555BD399D92412"),
        ("XBOX_ONE", "8F13AE697AE60784"),
        ("XBOX_SERIES", "D28E01700D90F52C"),
        ("PS4", "C6CD3D8752652D2A"),
        ("PS5", "6248F71B9D7C1E93"),
        ("HEADLESS", "699C82A6807668A7"),
    )
)
