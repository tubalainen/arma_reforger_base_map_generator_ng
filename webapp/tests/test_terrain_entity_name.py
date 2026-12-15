"""#531: each map's terrain entity, and so its terrain data folder, is its own."""
from services.entity_naming import terrain_entity_name
from services.enfusion_project_generator import EnfusionProjectGenerator
from services.setup_guide_generator import SetupGuideGenerator


def test_name_follows_the_map():
    assert terrain_entity_name("ESOKFF") == "ESOKFF_Terrain"
    assert terrain_entity_name("My-Map.v2") == "My_Map_v2_Terrain"
    assert terrain_entity_name("2024_Floda") == "Map_2024_Floda_Terrain"
    assert terrain_entity_name("") == "GeneratedMap_Terrain"


def test_two_maps_get_different_terrain_names():
    """The bug: every map named its entity "Terrain", one shared folder."""
    a, b = terrain_entity_name("FLODA"), terrain_entity_name("ESOKFF")
    assert a != b and "Terrain" not in (a, b)


def _layer(map_name):
    from tests.test_atlas2_alignment import _metadata_for_4km
    return EnfusionProjectGenerator(
        map_name=map_name, metadata=_metadata_for_4km()
    )._generate_default_layer()


def test_layer_uses_the_map_name_not_terrain():
    layer = _layer("FLODA")
    assert "GenericTerrainEntity FLODA_Terrain : " in layer
    assert "GenericTerrainEntity Terrain " not in layer


def test_manifest_states_name_and_paths():
    from services.import_manifest import build_import_manifest
    from tests.test_atlas2_alignment import _metadata_for_4km
    t = build_import_manifest("FLODA", _metadata_for_4km())["terrain"]
    assert t["entity_name"] == "FLODA_Terrain"
    assert t["data_dir"] == "Worlds/FLODA_Terrain"
    assert t["terr"] == "Worlds/FLODA_Terrain/FLODA_Terrain.terr"
    # The layer and the manifest must agree, or the importer writes the
    # terrain where the engine doesn't look.
    assert f"GenericTerrainEntity {t['entity_name']} : " in _layer("FLODA")


def test_setup_guide_names_the_entity(tmp_path):
    from tests.test_atlas2_alignment import _metadata_for_4km
    path = SetupGuideGenerator("FLODA", _metadata_for_4km()).generate(tmp_path)
    guide = path.read_text(encoding="utf-8")
    assert "**FLODA_Terrain** entity" in guide
    assert "Worlds/Terrain/" not in guide
