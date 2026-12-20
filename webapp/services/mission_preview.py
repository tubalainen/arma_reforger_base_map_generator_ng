"""
The scenario's preview picture (#658): an overview of the map from its
satellite image (else the colour map), with the map's name on it, referenced
from the mission header.

Nothing here is from memory (game 1.9 data paks and resource database):

* The fields: every vanilla mission header names its pictures in
  ``m_sIcon``, ``m_sLoadingScreen`` and ``m_sPreviewImage``
  (``21_GM_Eden``, ``23_Campaign``, ``CAH_Castle``, ``Scenario01_Intro``).
  ``GM_Eden`` gives icon and loading screen the same picture.
* The picture: vanilla's are ``.edds`` with one DDS + DX10 header and one
  mip, 1920x1080, 1024x576 or 800x800. ``MissionThumbnails/GM_Eden.edds`` is
  uncompressed BGRA8 sRGB (DXGI 91); ``GM_Arland.edds`` stores its mip in a
  ``COPY`` block. This file is both: DXGI 91 in a ``COPY`` block, its header
  fields those of ``GM_Eden.edds``.
* Its ``.meta``: the one Workbench 1.9 wrote for a registered ``.tif`` UI
  picture (``TIFFResourceClass`` on six platforms, ``TextureUnspecified``);
  the six preset GUIDs are the game's (``Configs/System/ResourceTypes``).
  The ``.tif`` is written beside it as the source, as Workbench keeps it, so
  a Workbench that rebuilds the ``.edds`` builds the same picture.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 16:9 like the loading screens; half of vanilla's 1920x1080 keeps the
# uncompressed file at 3.5 MB.
PREVIEW_SIZE = (1280, 720)
PREVIEW_DIR = "UI/Textures/MissionThumbnails"
# Tried in this order, in the job's output folder (before the export moves
# them to Sourcefiles/).
PREVIEW_SOURCES = ("satellite_map.png", "colour_map.png")

# The mission header fields that name a picture (vanilla headers).
MISSION_IMAGE_FIELDS = ("m_sIcon", "m_sLoadingScreen", "m_sPreviewImage")

# Workbench's own preset per platform for a texture without a name suffix
# (GUIDs checked against the game's resourceDatabase.rdb).
_TEXTURE_PRESETS = (
    ("PC", "DC555BD399D92412"),
    ("XBOX_ONE", "8F13AE697AE60784"),
    ("XBOX_SERIES", "D28E01700D90F52C"),
    ("PS4", "C6CD3D8752652D2A"),
    ("PS5", "6248F71B9D7C1E93"),
    ("HEADLESS", "699C82A6807668A7"),
)

_DXGI_B8G8R8A8_UNORM_SRGB = 91
# The DDS header fields of the vanilla MissionThumbnails/GM_Eden.edds.
_DDS_FLAGS = 659471
_ENF_TAG = 826691141          # 'ENF1', at byte 36 of every vanilla .edds
_DDPF_FOURCC = 4
_DDSCAPS_TEXTURE = 4096


def preview_paths(map_name: str) -> tuple[str, str]:
    """``(edds, tif)``: the picture's project paths."""
    stem = f"{PREVIEW_DIR}/{map_name}_Preview"
    return f"{stem}.edds", f"{stem}.tif"


def find_source(output_dir: Path) -> Optional[Path]:
    for name in PREVIEW_SOURCES:
        path = Path(output_dir) / name
        if path.is_file():
            return path
    return None


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001 - Pillow without FreeType: the bitmap font
        return ImageFont.load_default()


def render(source: Path, title: str, size: tuple[int, int] = PREVIEW_SIZE):
    """The overview picture: the whole map, cut to ``size``'s shape at its
    centre (never squashed), the map's name on a dark band along the foot."""
    from PIL import Image, ImageDraw

    w, h = size
    with Image.open(source) as src:
        src.draft("RGB", (w, h))
        img = src.convert("RGB")
    sw, sh = img.size
    # Cover: scale so both sides reach the target, then cut the middle.
    scale = max(w / sw, h / sh)
    tw, th = max(w, round(sw * scale)), max(h, round(sh * scale))
    img = img.resize((tw, th), Image.Resampling.LANCZOS)
    left, top = (tw - w) // 2, (th - h) // 2
    img = img.crop((left, top, left + w, top + h))

    band = round(h * 0.16)
    shade = Image.new("RGBA", (w, band), (0, 0, 0, 150))
    img.paste(shade, (0, h - band), shade)
    draw = ImageDraw.Draw(img)
    font = _font(round(band * 0.55))
    box = draw.textbbox((0, 0), title, font=font)
    tx = round(h * 0.04)
    ty = h - band + (band - (box[3] - box[1])) // 2 - box[1]
    draw.text((tx, ty), title, font=font, fill=(255, 255, 255))
    return img


def edds_bytes(img) -> bytes:
    """``img`` (RGB) as an uncompressed one-mip ``.edds``."""
    w, h = img.size
    r, g, b = img.convert("RGB").split()
    from PIL import Image

    body = Image.merge("RGBA", (b, g, r, Image.new("L", img.size, 255))).tobytes()
    header = struct.pack(
        "<4s31I",
        b"DDS ", 124, _DDS_FLAGS, h, w, len(body), 0, 1,
        0, _ENF_TAG, *([0] * 9),
        32, _DDPF_FOURCC, int.from_bytes(b"DX10", "little"), 32,
        0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
        _DDSCAPS_TEXTURE, 0, 0, 0, 0,
    )
    dx10 = struct.pack("<5I", _DXGI_B8G8R8A8_UNORM_SRGB, 3, 0, 1, 0)
    return header + dx10 + b"COPY" + struct.pack("<I", len(body)) + body


def edds_meta(guid: str, edds_path: str) -> str:
    configs = "\n".join(
        f'  TIFFResourceClass {platform} : "{{{preset}}}Configs/System/ResourceTypes/'
        f'{platform}/TextureUnspecified.conf" {{\n  }}'
        for platform, preset in _TEXTURE_PRESETS
    )
    return f'MetaFileClass {{\n Name "{{{guid}}}{edds_path}"\n Configurations {{\n{configs}\n }}\n}}\n'


def write_preview(output_dir: Path, map_name: str, title: str, guid: str) -> Optional[dict]:
    """Write the picture, its source and its ``.meta`` into the project.
    Returns ``{"edds", "source", "size"}`` or None when there is no map
    image to make it from (or it could not be made: never fatal)."""
    source = find_source(output_dir)
    if source is None:
        logger.info("Mission preview: no satellite or colour map, no picture")
        return None
    edds_rel, tif_rel = preview_paths(map_name)
    try:
        img = render(source, title)
        out = Path(output_dir)
        (out / PREVIEW_DIR).mkdir(parents=True, exist_ok=True)
        # The source first, the built file after it: Workbench rebuilds an
        # .edds only when it is older than its source.
        img.save(out / tif_rel, format="TIFF")
        (out / edds_rel).write_bytes(edds_bytes(img))
        with open(out / f"{edds_rel}.meta", "w", encoding="utf-8", newline="\n") as f:
            f.write(edds_meta(guid, edds_rel))
    except Exception as exc:  # noqa: BLE001 - a scenario without a picture still works
        logger.warning("Mission preview not written: %s", exc)
        for rel in (tif_rel, edds_rel, f"{edds_rel}.meta"):
            try:
                (Path(output_dir) / rel).unlink(missing_ok=True)
            except OSError:
                pass
        return None
    logger.info("Mission preview: %s from %s", edds_rel, source.name)
    return {"edds": edds_rel, "source": source.name, "size": list(img.size)}
