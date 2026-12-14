"""Importer #21: the airfield's road generators in the import manifest.

The runway edge band, edge lines and skid marks (#462) are RoadGeneratorEntity
splines in airfield.layer, not in roads.layer. The importer's Workbench step
builds every road generator in the world and checks the count against the
manifest, so it built "269 of 253". The manifest's `airfield` block states
them: how many, and each one's spline name.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from tests.test_import_manifest import SCHEMA_PATH, _validate  # noqa: E402
from tests.test_runway_borders_462 import _generator  # noqa: E402

AIRFIELD = [(7, "runway", [(700.0, 400.0), (700.0, 1500.0)], 40),
            (8, "taxiway", [(700.0, 900.0), (900.0, 900.0)], 20)]


def _generators_in(text: str) -> list[str]:
    """The SplineShapeEntity name over each RoadGeneratorEntity in a layer."""
    names, current = [], None
    for line in text.splitlines():
        m = re.match(r"^SplineShapeEntity (\S+) \{", line)
        if m:
            current = m.group(1)
        elif "RoadGeneratorEntity :" in line:
            names.append(current)
    return names


def test_every_road_generator_in_the_layer_is_listed_by_name():
    gen = _generator(AIRFIELD)
    text = gen._generate_airfield_layer()
    assert text is not None
    in_layer = _generators_in(text)
    # Presence first: the edge band, edge lines and skid marks are all there.
    assert len(in_layer) >= 3
    assert None not in in_layer
    listed = gen.airfield_road_generators
    assert [g["entity"] for g in listed] == in_layer
    kinds = {g["prefab"] for g in listed}
    assert {"RG_RunwayBorder_01", "RG_Runway_Line80_01"} <= kinds
    assert any(k.startswith("RG_SkidMarks_01") for k in kinds)
    for g in listed:
        assert f'"{g["prefab_fq"]}"' in text


def test_no_airfield_lists_none():
    gen = _generator([])
    assert gen._generate_airfield_layer() is None
    assert gen.airfield_road_generators == []


def test_a_second_layer_build_does_not_count_twice():
    gen = _generator(AIRFIELD)
    gen._generate_airfield_layer()
    first = len(gen.airfield_road_generators)
    gen._generate_airfield_layer()
    assert len(gen.airfield_road_generators) == first


def test_the_manifest_states_them_only_when_there_are_some():
    from services.import_manifest import build_import_manifest

    gens = [{"entity": "RunwayBorder_NW_001", "prefab": "RG_RunwayBorder_01",
             "prefab_fq": "{2C79C26BC806F931}Prefabs/WEGenerators/Decals/Runway/RG_RunwayBorder_01.et"},
            {"entity": "SkidMarks_NW_001", "prefab": "RG_SkidMarks_01",
             "prefab_fq": "{84B8E06FB235058C}Prefabs/WEGenerators/Decals/Runway/RG_SkidMarks_01.et"}]
    m = build_import_manifest("M", {"airfield_road_generators": gens})
    a = m["airfield"]
    assert a["layer"] == "Worlds/M_Layers/airfield.layer"
    assert a["generator_entity_class"] == "RoadGeneratorEntity"
    assert a["road_generator_count"] == 2
    assert [g["entity"] for g in a["road_generators"]] == ["RunwayBorder_NW_001", "SkidMarks_NW_001"]
    assert build_import_manifest("M", {})["airfield"] is None
    assert build_import_manifest("M", {"airfield_road_generators": []})["airfield"] is None


def test_the_schema_takes_the_block_and_null():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    sub = schema["properties"]["airfield"]
    good = {"layer": "Worlds/M_Layers/airfield.layer", "generator_entity_class": "RoadGeneratorEntity",
            "road_generator_count": 1,
            "road_generators": [{"entity": "RunwayBorder_NW_001", "prefab_fq": "{2C79C26BC806F931}x.et"}]}
    assert not _validate(good, sub, schema)
    assert not _validate(None, sub, schema)
    assert _validate({**good, "road_generator_count": 0}, sub, schema)
