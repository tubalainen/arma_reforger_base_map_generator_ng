"""Trees in a `.wst` streaming file (#740).

The Map Importer builds Worlds/<map>.wst from vegetation.layer with
Workbench's -builddata, checks the log's `streamable <bytes> <N>` count
against import_manifest.json (forests.wst.expected_streamable), and swaps
in Reference/vegetation_without_trees.layer. These tests hold the
generator's half: the world block that makes -builddata write a .wst, the
exact count, and a tree-less copy that keeps every spline and generator.
"""
import json
import re

import pytest

import tests.test_forest_planter as T
from config.forest_trees import (
    TREE_MAX_OBJECTS,
    VEGETATION_WITHOUT_TREES,
    WORLD_STREAMING_BLOCK_M,
)
from services.tree_storage import count_trees, strip_trees


# --- strip_trees / count_trees on hand-written layer text ------------------

LAYER = '''// header
SplineShapeEntity Forest_A {
 coords 10.000 5.000 20.000
 Points {
  ShapePoint sp_0 {
   Position 0 0 0
  }
 }
 {
  ForestGeneratorEntity : "{850A42E16C5B104D}Prefabs/WEGenerators/Forest/FG_Forest_Birch.et" {
   coords 0.000 0.000 0.000
   {
    $grp Tree : "{0000000000000001}Prefabs/Vegetation/A.et" {
     {
      coords 1.000 0.500 1.000
     }
     {
      coords 2.000 0.500 2.000
     }
    }
    Tree : "{0000000000000002}Prefabs/Vegetation/B.et" {
     coords 3.000 0.500 3.000
     angles 0.000 10.000 0.000
     scale 1.000
    }
   }
  }
 }
}
PolylineShapeEntity Hedge_1 {
 coords 0.000 0.000 0.000
 Points {
  ShapePoint sp_0 {
   Position 0 0 0
  }
 }
 {
  PrefabGeneratorEntity : "{59B839313DD31D8C}Prefabs/WEGenerators/Bushline/PG.et" {
   coords 0.000 0.000 0.000
   {
    Tree : "{0000000000000003}Prefabs/Vegetation/C.et" {
     coords 1.000 0.000 1.000
    }
   }
  }
 }
}
Tree : "{0000000000000004}Prefabs/Vegetation/D.et" {
 coords 100.000 0.000 200.000
 angles 0.000 45.000 0.000
 scale 0.900
}
'''


class TestStripAndCount:
    def test_counts_every_tree_entity(self):
        # 2 in the group, 1 alone in the forest, 1 in the hedge, 1 top-level.
        assert count_trees(LAYER) == 5

    def test_the_stripped_text_holds_no_tree_and_every_generator(self):
        bare = strip_trees(LAYER)
        assert count_trees(bare) == 0
        assert "Tree :" not in bare and "coords 100.000" not in bare
        for kept in ("SplineShapeEntity Forest_A {", "ForestGeneratorEntity :",
                     "PolylineShapeEntity Hedge_1 {", "PrefabGeneratorEntity :",
                     "ShapePoint sp_0 {", "// header"):
            assert bare.count(kept) == LAYER.count(kept), kept
        assert bare.count("{") == bare.count("}")

    def test_an_emptied_children_block_goes_with_its_trees(self):
        bare = strip_trees(LAYER)
        # The generator closes right after its own coords: no bare `{ }`
        # left where its trees were.
        assert re.search(
            r'FG_Forest_Birch\.et" \{\n   coords 0\.000 0\.000 0\.000\n  \}\n', bare
        ), bare
        assert not re.search(r"^\s*\{\n\s*\}$", bare, re.M)

    def test_text_without_trees_is_unchanged(self):
        bare = strip_trees(LAYER)
        assert strip_trees(bare) == bare


# --- the generated project ---------------------------------------------------

@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A forest, a hedge and a single tree, generated in full."""
    mp = pytest.MonkeyPatch()
    import services.enfusion_project_generator as epg
    mp.setattr(epg, "TREE_LINE_PREFABS", {"hedge": T._HEDGE_PATH})
    mp.setattr(epg, "TREE_LINE_PREFAB_GUIDS", {T._HEDGE_PATH: "59B839313DD31D8C"})
    mp.setattr(epg, "TREE_LINE_RECIPES", {T._HEDGE_PATH: T._ROW})
    mp.setattr(epg, "SINGLE_TREE_SPECIES", T._ROW_KINDS)
    tmp = tmp_path_factory.mktemp("wst")
    try:
        gen, layers = T._generate(tmp, trees=T._tree_features())
    finally:
        mp.undo()
    root = tmp / "p"
    world = (root / "Worlds" / "TestMap_Layers" / "default.layer").read_text(encoding="utf-8")
    return {"gen": gen, "layers": layers, "root": root, "world_layer": world}


class TestTheWorldBlock:
    def test_the_world_carries_streaming_block_and_bounds(self, project):
        default = project["world_layer"]
        start = default.index("GenericWorldEntity world :")
        world = default[start:default.index("\n}\n", start)]
        assert f"\n streamingBlock {WORLD_STREAMING_BLOCK_M}\n" in world + "\n"
        lo = re.search(r"^ boundMins (\S+) (\S+) (\S+)$", world, re.M)
        hi = re.search(r"^ boundMaxs (\S+) (\S+) (\S+)$", world, re.M)
        assert lo and hi
        lo, hi = [float(v) for v in lo.groups()], [float(v) for v in hi.groups()]
        gen = project["gen"]
        # The whole terrain, from below its lowest ground to above its highest.
        assert lo[0] < 0 and lo[2] < 0
        assert hi[0] > gen.terrain_width and hi[2] > gen.terrain_depth
        assert lo[1] < gen.min_elevation and hi[1] > gen.max_elevation + 50

    def test_the_bounds_hold_every_tree(self, project):
        default = project["world_layer"]
        lo = [float(v) for v in re.search(r"^ boundMins (\S+) (\S+) (\S+)$", default, re.M).groups()]
        hi = [float(v) for v in re.search(r"^ boundMaxs (\S+) (\S+) (\S+)$", default, re.M).groups()]
        trees = T._all_trees(project["layers"]["vegetation"])
        assert len(trees)
        for axis in range(3):
            assert (trees[:, axis] > lo[axis]).all() and (trees[:, axis] < hi[axis]).all()


class TestTheCount:
    def test_expected_streamable_is_every_tree_entity_in_the_layer(self, project):
        gen, veg = project["gen"], project["layers"]["vegetation"]
        # The forest, the hedge, the single tree and the edge shrubs.
        assert gen.tree_lines and gen.single_tree_count == 1 and gen.edge_shrub_count
        wst = gen.tree_summary()["wst"]
        assert wst["build"] is True
        assert wst["expected_streamable"] == count_trees(veg) == gen.tree_count

    def test_the_cap_is_eight_million(self):
        assert TREE_MAX_OBJECTS == 8_000_000


class TestTheTreelessCopy:
    def test_it_is_written_outside_the_layers_folder(self, project):
        root = project["root"]
        path = root / VEGETATION_WITHOUT_TREES
        assert path.is_file()
        assert not any(p.name == path.name for p in root.joinpath("Worlds").rglob("*.layer"))

    def test_it_holds_every_spline_and_generator_and_no_tree(self, project):
        veg = project["layers"]["vegetation"]
        bare = (project["root"] / VEGETATION_WITHOUT_TREES).read_text(encoding="utf-8")
        assert count_trees(bare) == 0 and "Tree :" not in bare
        for kind in ("SplineShapeEntity ", "PolylineShapeEntity ",
                     "ForestGeneratorEntity :", "PrefabGeneratorEntity :", "ShapePoint "):
            assert bare.count(kind) == veg.count(kind), kind
        assert bare.count("{") == bare.count("}")
        assert "THIS COPY HOLDS NO TREES" in bare

    def test_it_is_the_layer_stripped(self, project):
        """Built from the pieces, it must equal stripping the whole layer,
        but for its note."""
        veg = project["layers"]["vegetation"]
        bare = (project["root"] / VEGETATION_WITHOUT_TREES).read_text(encoding="utf-8")
        from services.enfusion_project_generator import EnfusionProjectGenerator
        assert bare.replace(EnfusionProjectGenerator._WITHOUT_TREES_NOTE, "") == strip_trees(veg)

    def test_no_copy_without_trees(self, tmp_path):
        gen, _ = T._generate(tmp_path, plant=False)
        assert gen.tree_count == 0
        assert not (tmp_path / "p" / VEGETATION_WITHOUT_TREES).exists()
        assert gen.tree_summary()["wst"]["build"] is False


class TestTheManifest:
    def test_forests_wst_tells_the_importer_what_to_do(self, project):
        from services.import_manifest import build_import_manifest
        gen = project["gen"]
        manifest = build_import_manifest(
            "TestMap", {"forest_trees": gen.tree_summary()},
            forest_splines=gen.forest_splines,
        )
        wst = manifest["forests"]["wst"]
        assert wst["build"] is True
        assert wst["build_layers"] == ["default.layer", "vegetation.layer"]
        assert wst["expected_streamable"] == gen.tree_count
        assert wst["wst_file"] == "Worlds/TestMap.wst"
        assert wst["replace_layer"] == "Worlds/TestMap_Layers/vegetation.layer"
        assert wst["replacement"] == VEGETATION_WITHOUT_TREES
        assert wst["streaming_block"] == WORLD_STREAMING_BLOCK_M
        assert set(wst["world_bounds"]) == {"min", "max"}
        json.dumps(manifest)

    def test_no_build_without_trees(self):
        from services.import_manifest import build_import_manifest
        wst = build_import_manifest("M", {"forest_trees": {}})["forests"]["wst"]
        assert wst["build"] is False and wst["replacement"] is None
        assert wst["expected_streamable"] == 0


class TestTheGuide:
    def test_the_guide_names_the_streaming_file_and_the_manual_cost(self, tmp_path):
        metadata = T._guide_metadata(forest_trees={
            "enabled": True, "tree_count": 3_000_000, "forests_planted": 10,
            "density_factor": 1.0, "max_objects": TREE_MAX_OBJECTS,
        })
        guide = T._guide(metadata, tmp_path)
        assert ".wst" in guide and "vegetation_without_trees.layer" in guide
        assert "A manual import keeps them as text" in guide

    def test_a_small_map_gets_no_manual_warning(self, tmp_path):
        metadata = T._guide_metadata(forest_trees={
            "enabled": True, "tree_count": 20_000, "forests_planted": 2,
            "density_factor": 1.0, "max_objects": TREE_MAX_OBJECTS,
        })
        guide = T._guide(metadata, tmp_path)
        assert ".wst" in guide
        assert "A manual import keeps them as text" not in guide
