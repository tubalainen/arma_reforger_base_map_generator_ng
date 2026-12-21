"""
The scenario's preview picture (#658).

Guards assert presence on a populated project first, so a header that never
gets the fields cannot pass by accident.
"""

from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.mission_preview import (  # noqa: E402
    MISSION_IMAGE_FIELDS,
    PREVIEW_SIZE,
    edds_bytes,
    edds_meta,
    render,
)
from tests.test_scenario_subscene import _gen  # noqa: E402


def _satellite(path: Path, size=(900, 300)):
    """A wide test 'satellite': red left third, green middle, blue right."""
    from PIL import Image

    img = Image.new("RGB", size, (0, 255, 0))
    w, h = size
    img.paste((255, 0, 0), (0, 0, w // 3, h))
    img.paste((0, 0, 255), (2 * w // 3, 0, w, h))
    img.save(path)
    return path


def _dds(blob: bytes) -> dict:
    head = struct.unpack("<4s31I", blob[:128])
    dx10 = struct.unpack("<5I", blob[128:148])
    return {
        "magic": head[0], "size": head[1], "flags": head[2], "h": head[3], "w": head[4],
        "pitch": head[5], "mips": head[7], "enf": head[9], "fourcc": head[21].to_bytes(4, "little"),
        "dxgi": dx10[0], "dim": dx10[1], "tag": blob[148:152],
        "body": struct.unpack("<I", blob[152:156])[0],
    }


class TestEdds:
    def test_header_matches_the_vanilla_thumbnail(self):
        # MissionThumbnails/GM_Eden.edds (game 1.9): DDS 124, flags 659471,
        # one mip, 'ENF1' at byte 36, DX10 dxgi 91 texture2d.
        from PIL import Image

        blob = edds_bytes(Image.new("RGB", (40, 20), (10, 20, 30)))
        d = _dds(blob)
        assert d["magic"] == b"DDS " and d["size"] == 124 and d["flags"] == 659471
        assert (d["w"], d["h"]) == (40, 20)
        assert d["mips"] == 1
        assert blob[36:40] == b"ENF1"
        assert d["fourcc"] == b"DX10" and d["dxgi"] == 91 and d["dim"] == 3
        assert d["tag"] == b"COPY" and d["body"] == d["pitch"] == 40 * 20 * 4
        assert len(blob) == 156 + 40 * 20 * 4

    def test_body_is_bgra_top_row_first(self):
        from PIL import Image

        img = Image.new("RGB", (4, 2), (1, 2, 3))
        img.putpixel((0, 0), (200, 100, 50))
        body = edds_bytes(img)[156:]
        assert body[:4] == bytes((50, 100, 200, 255))
        assert body[4:8] == bytes((3, 2, 1, 255))


class TestRender:
    def test_wide_map_is_cut_not_squashed(self, tmp_path):
        img = render(_satellite(tmp_path / "s.png"), "Test")
        assert img.size == PREVIEW_SIZE
        # 900x300 covers 1280x720 at 2.4x: 2160 wide, the middle 1280 kept,
        # so the edges are the red and blue thirds, cut, the centre green.
        y = 100
        assert img.getpixel((5, y))[0] > 200
        assert img.getpixel((PREVIEW_SIZE[0] // 2, y))[1] > 200
        assert img.getpixel((PREVIEW_SIZE[0] - 5, y))[2] > 200

    def test_name_is_drawn_on_the_band(self, tmp_path):
        src = _satellite(tmp_path / "s.png")
        plain = render(src, "")
        named = render(src, "SE_60N_13E")
        w, h = PREVIEW_SIZE
        band = (0, int(h * 0.85), w // 2, h)
        assert plain.crop(band).tobytes() != named.crop(band).tobytes()
        # Above the band the picture is untouched.
        assert plain.crop((0, 0, w, h // 2)).tobytes() == named.crop((0, 0, w, h // 2)).tobytes()


class TestMeta:
    def test_meta_is_workbenchs_tif_layout(self):
        text = edds_meta("0123456789ABCDEF", "UI/Textures/MissionThumbnails/X_Preview.edds")
        assert text.startswith('MetaFileClass {\n Name "{0123456789ABCDEF}UI/Textures/MissionThumbnails/X_Preview.edds"')
        platforms = re.findall(r"TIFFResourceClass (\w+) : \"\{([0-9A-F]{16})\}Configs/System/"
                               r"ResourceTypes/(\w+)/TextureUnspecified.conf\"", text)
        assert len(platforms) == 6
        assert {p for p, _, _ in platforms} == {"PC", "XBOX_ONE", "XBOX_SERIES", "PS4", "PS5", "HEADLESS"}
        assert all(p == q for p, _, q in platforms)
        assert ("PC", "DC555BD399D92412", "PC") in platforms


class TestProject:
    @pytest.fixture
    def project(self, tmp_path):
        _satellite(tmp_path / "satellite_map.png")
        gen = _gen()
        files = gen.generate_all(tmp_path)
        return gen, files, tmp_path

    def test_picture_source_and_meta_are_written(self, project):
        gen, files, root = project
        assert gen.preview is not None
        edds = root / "UI/Textures/MissionThumbnails/TestMap_Preview.edds"
        assert Path(files["mission.preview.edds"]) == edds
        assert edds.is_file()
        assert (root / "UI/Textures/MissionThumbnails/TestMap_Preview.tif").is_file()
        meta = (root / "UI/Textures/MissionThumbnails/TestMap_Preview.edds.meta").read_text(encoding="utf-8")
        assert f'Name "{{{gen.preview_guid}}}UI/Textures/MissionThumbnails/TestMap_Preview.edds"' in meta
        d = _dds(edds.read_bytes())
        assert (d["w"], d["h"]) == PREVIEW_SIZE
        assert gen.preview == {"edds": "UI/Textures/MissionThumbnails/TestMap_Preview.edds",
                               "source": "satellite_map.png", "size": list(PREVIEW_SIZE)}

    def test_header_names_the_picture_in_all_three_fields(self, project):
        gen, files, _ = project
        conf = Path(files["mission.conf"]).read_text(encoding="utf-8")
        ref = f'"{{{gen.preview_guid}}}UI/Textures/MissionThumbnails/TestMap_Preview.edds"'
        for field in MISSION_IMAGE_FIELDS:
            assert f" {field} {ref}\n" in conf
        assert conf.startswith("SCR_MissionHeader {\n World ")
        assert conf.rstrip().endswith("}")
        others = {gen.project_guid, gen.world_ent_guid, gen.mission_conf_guid, gen.scenario_ent_guid}
        assert gen.preview_guid not in others

    def test_colour_map_is_the_fallback(self, tmp_path):
        _satellite(tmp_path / "colour_map.png")
        gen = _gen()
        gen.generate_all(tmp_path)
        assert gen.preview["source"] == "colour_map.png"

    def test_no_map_image_no_picture_no_fields(self, tmp_path):
        gen = _gen()
        files = gen.generate_all(tmp_path)
        assert gen.preview is None
        assert "mission.preview.edds" not in files
        conf = Path(files["mission.conf"]).read_text(encoding="utf-8")
        assert "m_sName" in conf
        for field in MISSION_IMAGE_FIELDS:
            assert field not in conf
        assert not (tmp_path / "UI").exists()

    def test_a_broken_image_leaves_nothing_behind(self, tmp_path):
        (tmp_path / "satellite_map.png").write_bytes(b"not a png")
        gen = _gen()
        files = gen.generate_all(tmp_path)
        assert gen.preview is None
        conf = Path(files["mission.conf"]).read_text(encoding="utf-8")
        assert "m_sPreviewImage" not in conf
        assert not list((tmp_path / "UI").rglob("*.*")) if (tmp_path / "UI").exists() else True
