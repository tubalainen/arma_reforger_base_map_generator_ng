"""
Tests for import_manifest.json — the machine-readable import contract.

The failure mode this guards is **drift**: the manifest and SETUP_GUIDE.md
describing the same job differently, or the manifest naming a spline or a file
that is not in the package. Both have bitten this project before (two files
that drifted; issue #197's collapsed axes), so the checks here are
deliberately about *agreement with reality* rather than shape alone.

Fixture design matters as much as the assertions. ``#198`` hid for four years
behind a test that asserted absence over an empty fixture, so:

* the terrain is **rectangular** (X != Z) — a square fixture cannot catch a
  collapsed axis,
* the height scale is **not** the engine default,
* the roads force a **skip** (too few points), a **clip** (out of bounds) and
  a **_partN chunk** (over the spline point cap), so the manifest is tested
  against a layer where the emitted names are *not* simply one per input road,
* every test asserts the thing it inspects is **non-empty before** asserting
  anything about its contents.

Schema validation is hand-rolled: ``jsonschema`` is not in
``webapp/requirements.txt`` and this is not worth a new pinned dependency in
the shipped image. The validator below covers the keywords the schema
actually uses.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

SCHEMA_PATH = WEBAPP_DIR / "schemas" / "import_manifest.schema.json"

# Terrain for the fixture: 1280 x 640 faces at 2 m = 2560 x 1280 m.
# Rectangular on purpose, and both axes are whole multiples of the 128-face
# tile so `tiles` works out exactly (10 x 5).
FACES_X, FACES_Z = 1280, 640
CELL = 2.0
# Not the engine default (0.03125), so a hardcoded default would be caught.
HEIGHT_SCALE = 0.0625


# ---------------------------------------------------------------------------
# A small JSON Schema subset validator (no external dependency)
# ---------------------------------------------------------------------------

def _validate(instance, schema, root=None, path="$") -> list[str]:
    """Validate `instance` against `schema`; return a list of error strings."""
    root = root if root is not None else schema
    errors: list[str] = []

    if "$ref" in schema:
        ref = schema["$ref"]
        assert ref.startswith("#/"), f"only local refs supported, got {ref}"
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        return _validate(instance, target, root, path)

    if "oneOf" in schema:
        matches = [
            sub for sub in schema["oneOf"]
            if not _validate(instance, sub, root, path)
        ]
        if len(matches) != 1:
            errors.append(f"{path}: matched {len(matches)} of oneOf, expected exactly 1")
        return errors

    if "const" in schema:
        if instance != schema["const"]:
            errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
        return errors

    types = schema.get("type")
    if types is not None:
        allowed = types if isinstance(types, list) else [types]
        if not _type_ok(instance, allowed):
            errors.append(f"{path}: expected type {allowed}, got {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is none of {schema['enum']}")

    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing required key {key!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{path}: unexpected key {key!r}")
        elif isinstance(schema.get("additionalProperties"), dict):
            for key in instance:
                if key not in props:
                    errors.extend(_validate(
                        instance[key], schema["additionalProperties"], root, f"{path}.{key}"))
        for key, sub in props.items():
            if key in instance:
                errors.extend(_validate(instance[key], sub, root, f"{path}.{key}"))

    elif isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: fewer than minItems {schema['minItems']}")
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(instance):
                errors.extend(_validate(item, item_schema, root, f"{path}[{i}]"))

    elif isinstance(instance, str):
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: {instance!r} does not match {schema['pattern']}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum")

    return errors


def _type_ok(instance, allowed: list[str]) -> bool:
    for t in allowed:
        if t == "null" and instance is None:
            return True
        if t == "boolean" and isinstance(instance, bool):
            return True
        # bool is a subclass of int in Python; never let it satisfy a number
        if t == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
            return True
        if t == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
            return True
        if t == "string" and isinstance(instance, str):
            return True
        if t == "array" and isinstance(instance, list):
            return True
        if t == "object" and isinstance(instance, dict):
            return True
    return False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _IdentityTransformer:
    """WGS84 lon/lat * 1000 -> terrain-local metres (same trick as the roads tests)."""

    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def _metadata() -> dict:
    """Metadata for a rectangular, non-default-height-scale coastal map."""
    return {
        "generator": "Arma Reforger Base Map Generator",
        "generated_at": "2026-12-04T10:11:12.131415",
        "heightmap": {
            # (N+1) vertices per axis
            "dimensions": f"{FACES_X + 1}x{FACES_Z + 1}",
            "terrain_grid_size": f"{FACES_X}x{FACES_Z}",
            "terrain_size_m": f"{int(FACES_X * CELL)}x{int(FACES_Z * CELL)}",
            "grid_cell_size_m": CELL,
            "format": "16-bit PNG + ESRI ASCII Grid",
        },
        "elevation": {
            "source": "Copernicus GLO-30",
            "min_elevation_m": -12.5,
            "max_elevation_m": 743.25,
            "land_datum_m": 11.0,
            "is_coastal_map": True,
            "absolute_min_elevation_m": -1.5,
            "absolute_max_elevation_m": 754.25,
            "dialog_height_scale": HEIGHT_SCALE,
            "height_scale": 0.0113,
            "height_offset": 0,
        },
        "surface_masks": {
            "count": 4,
            "surfaces": ["grass", "rock", "asphalt", "sand", "crop"],
            "surfaces_present": ["grass", "rock", "asphalt", "sand"],
            "skipped_surfaces": ["crop"],
            "format": "8-bit grayscale PNG",
            "coverage": {
                "recommended_default": "grass",
                "per_surface": {
                    "grass": {"percentage": 58.5},
                    "rock": {"percentage": 7.25},
                    "asphalt": {"percentage": 2.0},
                    "sand": {"percentage": 1.125},
                },
            },
        },
        "roads": {"total_segments": 4, "by_surface": {"asphalt": 4}},
        "satellite": {
            "file": "satellite_map.png",
            "source": "Sentinel-2 Cloudless (EOX)",
            "dimensions": "4096x2048",
            "format": "PNG",
        },
        "input": {"bbox": {"south": 0.0, "north": 1.28, "west": 0.0, "east": 2.56}},
        "enfusion_import": {
            "heightmap_file": "heightmap.asc",
            "heightmap_png": "heightmap.png",
            "satellite_map": "satellite_map.png",
            "recommended_settings": {
                "terrain_grid_size": f"{FACES_X}x{FACES_Z}",
                "terrain_size": f"{int(FACES_X * CELL)}x{int(FACES_Z * CELL)}",
                "grid_cell_size": CELL,
                "height_scale": HEIGHT_SCALE,
                "invert_x_axis": False,
                "invert_z_axis": True,
            },
        },
    }


def _roads() -> list[dict]:
    """
    Four roads that exercise every emission path:

    0. normal, named      -> one spline
    1. only one point     -> SKIPPED  (len(points) < 2)
    2. far out of bounds  -> CLIPPED  (< 2 points inside the terrain)
    3. very long          -> CHUNKED  into `_partN` splines

    So the emitted spline names are provably not one-per-road, which is the
    whole reason the manifest reads the generator's own record.
    """
    def base(idx, **kw):
        road = {
            "osm_id": 5000 + idx,
            "name": "",
            "highway_type": "primary",
            "surface": "asphalt",
            "width_m": 6.0,
            "built_width_m": 12.0,
            "is_bridge": False,
            "is_tunnel": False,
            "enfusion_prefab": "RG_Road_Asphalt_E_01",
        }
        road.update(kw)
        return road

    # In-bounds coordinates: x*1000 must land within 0..2560, z*1000 within 0..1280
    normal = base(
        0,
        name="E6",
        spline_points=[{"x": 0.2, "y": 0.2, "z": 0}, {"x": 0.4, "y": 0.3, "z": 0},
                       {"x": 0.6, "y": 0.4, "z": 0}],
    )
    too_short = base(1, spline_points=[{"x": 0.5, "y": 0.5, "z": 0}])
    out_of_bounds = base(
        2,
        spline_points=[{"x": 90.0, "y": 90.0, "z": 0}, {"x": 91.0, "y": 91.0, "z": 0}],
    )
    # Long zig-zag: enough distinct vertices to survive simplification and
    # exceed MAX_SPLINE_POINTS, forcing a chunk split.
    long_pts = []
    for i in range(520):
        long_pts.append({
            "x": 0.05 + i * 0.004,
            "y": 0.2 + (0.25 if i % 2 else 0.0),
            "z": 0,
        })
    long_road = base(3, name="Longroad", spline_points=long_pts)

    for r in (normal, too_short, out_of_bounds, long_road):
        r["point_count"] = len(r["spline_points"])
    return [normal, too_short, out_of_bounds, long_road]


def _forests() -> list[dict]:
    """Three forests inside the 2560 x 1280 m fixture terrain, far enough
    apart not to merge: two typed ones and a scrub patch, which is what
    tells a generator from an outline."""
    def square(x: float, z: float, **props) -> dict:
        ring = [[x, z], [x + 0.4, z], [x + 0.4, z + 0.4], [x, z + 0.4], [x, z]]
        return {
            "type": "Feature",
            "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }
    return [
        square(0.1, 0.1, leaf_type="needleleaved"),
        square(0.9, 0.1, leaf_type="broadleaved"),
        square(1.7, 0.1, type="scrub"),
    ]


@pytest.fixture
def generated(monkeypatch):
    """Run the roads layer, then build the manifest from the same generator.

    Since #316 every forest type has a generator; scrub is taken out of
    the table here so the fixture still has an outline to tell apart."""
    import config.forests as forests
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.import_manifest import build_import_manifest

    monkeypatch.delitem(forests.KNOWN_FOREST_PREFABS, "scrub")

    metadata = _metadata()
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata=metadata,
        road_data={"roads": _roads()},
        transformer=_IdentityTransformer(),
        elevation_array=None,
        forest_features={"type": "FeatureCollection", "features": _forests()},
    )
    gen._reset_naming_state()
    layer = gen._generate_roads_layer()
    vegetation = gen._generate_vegetation_layer()
    manifest = build_import_manifest(
        "TestMap", metadata, gen.road_splines, gen.forest_splines,
    )
    return {
        "gen": gen, "layer": layer, "vegetation": vegetation,
        "manifest": manifest, "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# The fixture must actually exercise what it claims
# ---------------------------------------------------------------------------

class TestFixtureIsNotVacuous:
    def test_layer_has_entities_and_a_chunked_road(self, generated):
        layer = generated["layer"]
        names = re.findall(r"SplineShapeEntity (\S+) \{", layer)
        assert names, "fixture produced no splines - every later assertion would be vacuous"
        assert any("_part" in n for n in names), (
            "fixture did not force a chunk split; the manifest would never be "
            "tested against renamed _partN entities"
        )

    def test_some_roads_were_dropped(self, generated):
        """A skip and a clip must really have happened."""
        splines = generated["manifest"]["roads"]["splines"]
        osm_ids = {s["osm_id"] for s in splines}
        assert 5001 not in osm_ids, "the too-short road should have been skipped"
        assert 5002 not in osm_ids, "the out-of-bounds road should have been clipped"
        assert 5000 in osm_ids and 5003 in osm_ids

    def test_terrain_is_rectangular_and_scale_is_not_default(self, generated):
        from config.terrain import DEFAULT_HEIGHT_SCALE

        terrain = generated["manifest"]["terrain"]
        assert terrain["grid_size_faces"]["x"] != terrain["grid_size_faces"]["z"]
        assert terrain["height_scale"] != DEFAULT_HEIGHT_SCALE


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_schema_file_is_valid_json(self):
        assert SCHEMA_PATH.exists(), f"schema missing at {SCHEMA_PATH}"
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert schema["type"] == "object"

    def test_manifest_matches_schema(self, generated):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        errors = _validate(generated["manifest"], schema)
        assert not errors, "manifest does not match schema:\n  " + "\n  ".join(errors)

    def test_manifest_is_json_serialisable(self, generated):
        text = json.dumps(generated["manifest"], indent=2)
        assert json.loads(text) == generated["manifest"]

    def test_schema_version_matches_config(self, generated):
        from config.enfusion import IMPORT_MANIFEST_SCHEMA_VERSION

        assert generated["manifest"]["schema_version"] == IMPORT_MANIFEST_SCHEMA_VERSION

    # --- the validator itself must be able to fail --------------------------
    # A hand-rolled validator that always passes is worse than none, so
    # mutate a valid manifest and require each mutation to be rejected.
    @pytest.mark.parametrize(
        "mutate,why",
        [
            (lambda m: m.pop("terrain"), "missing required section"),
            (lambda m: m.update(schema_version="1"), "wrong type for schema_version"),
            (lambda m: m["terrain"]["grid_size_faces"].pop("z"), "collapsed terrain axis"),
            (lambda m: m["heightmap"].update(resample_heights=True), "resample_heights must stay false"),
            (lambda m: m["roads"].update(generator_entity_class="Nope"), "wrong generator class"),
            (lambda m: m["project"].update(depends_on=["not-a-guid"]), "malformed GUID"),
            (lambda m: m["roads"]["splines"][0].update(prefab_fq="PrefabLibrary/x.et"), "fq without {GUID}"),
            (lambda m: m["surfaces"]["masks"][0].update(mask="C:/abs/path.png"), "non package-relative path"),
            (lambda m: m["surfaces"]["masks"][0].update(surprise=1), "unexpected key in a mask entry"),
            (lambda m: m.update(surprise=1), "unexpected top-level key"),
            (lambda m: m["terrain"].update(cell_size_m=0), "cell size must be > 0"),
            (lambda m: m["roads"].update(generators_in_layer="yes"), "generators_in_layer must be a bool"),
            (lambda m: m["roads"]["splines"][0].update(generator_in_layer=1), "generator_in_layer must be a bool"),
            (lambda m: m["roads"]["splines"][0].update(road_width_m="5"), "road_width_m must be a number"),
            (lambda m: m["roads"]["splines"][0].update(road_width_m=0), "road_width_m must be > 0"),
            (lambda m: m["in_game_map"].pop("export_world"), "in_game_map needs its world"),
            (lambda m: m["lakes"].update(with_generator=-1), "lake count must be >= 0"),
            (lambda m: m["stones"].update(by_class={"forest": "3"}), "a count in a free-key object must be a number"),
            (lambda m: m["stones"].update(factor_by_class={"forest": 1.5}), "a share is at most 1"),
            (lambda m: m["stones"].update(blockig_mark={"status": "?", "used": False}), "status outside its enum"),
        ],
    )
    def test_validator_rejects_broken_manifests(self, generated, mutate, why):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        broken = json.loads(json.dumps(generated["manifest"]))
        mutate(broken)
        assert _validate(broken, schema), f"validator failed to catch: {why}"


# ---------------------------------------------------------------------------
# Agreement with the layer file that actually shipped
# ---------------------------------------------------------------------------

class TestAgreesWithRoadsLayer:
    def test_spline_names_match_the_layer_exactly(self, generated):
        layer_names = re.findall(r"SplineShapeEntity (\S+) \{", generated["layer"])
        manifest_names = [s["entity"] for s in generated["manifest"]["roads"]["splines"]]

        assert layer_names, "no splines in the layer"
        assert manifest_names, "no splines in the manifest"
        assert set(manifest_names) == set(layer_names), (
            "manifest splines disagree with roads.layer:\n"
            f"  only in manifest: {sorted(set(manifest_names) - set(layer_names))}\n"
            f"  only in layer:    {sorted(set(layer_names) - set(manifest_names))}"
        )

    def test_every_spline_says_how_wide_it_is_built(self, generated):
        """The heightmap is levelled and the mask painted for the road the
        prefab builds, not for the OSM width (#317); a reader that checks one
        against the other needs both, on every part of a chunked road too."""
        splines = generated["manifest"]["roads"]["splines"]
        assert splines
        assert [s["built_width_m"] for s in splines] == [12.0] * len(splines)
        assert {s["width_m"] for s in splines} == {6.0}

    def test_spline_names_are_unique(self, generated):
        names = [s["entity"] for s in generated["manifest"]["roads"]["splines"]]
        assert len(names) == len(set(names)), f"duplicate spline names: {names}"

    def test_spline_count_matches(self, generated):
        roads = generated["manifest"]["roads"]
        assert roads["spline_count"] == len(roads["splines"])

    def test_fq_prefab_matches_the_layer_comment(self, generated):
        """Where the layer quotes an `fq:` token, the manifest must carry the same string."""
        fq_in_layer = set(re.findall(r"fq: (\{[0-9A-F]{16}\}\S+\.et)", generated["layer"]))
        fq_in_manifest = {
            s["prefab_fq"] for s in generated["manifest"]["roads"]["splines"]
            if s["prefab_fq"]
        }
        assert fq_in_layer, "fixture produced no fq tokens"
        assert fq_in_manifest == fq_in_layer

    def test_generators_in_layer_match_the_layer(self, generated):
        """#314: the manifest says which splines already carry their
        RoadGeneratorEntity, counted from the layer that was written, so an
        importer never attaches a second one."""
        roads = generated["manifest"]["roads"]
        in_layer = re.findall(
            r'RoadGeneratorEntity : "(\{[0-9A-F]{16}\}[^"]+\.et)"', generated["layer"]
        )
        assert in_layer, "fixture produced no generator children"
        flagged = [s for s in roads["splines"] if s["generator_in_layer"]]
        assert roads["generator_count"] == len(in_layer) == len(flagged)
        assert roads["generators_in_layer"] is True
        # #353: every generator is written with its road built.
        built = re.findall(r"\n\s+RoadEntity \{\n", generated["layer"])
        assert len(built) == len(in_layer)
        assert roads["road_count"] == len(in_layer)
        assert roads["generators_without_road"] == 0
        assert all(s["road_in_layer"] for s in flagged)
        assert roads["roads_built_in_layer"] is True
        assert sorted(s["prefab_fq"] for s in flagged) == sorted(in_layer)

    def test_unknown_road_child_falls_back_to_an_empty_generator(self, monkeypatch):
        """#353: never a guessed ID. A prefab whose RoadEntity child is not
        known keeps today's empty generator, and the manifest counts it."""
        import config.roads as roads
        from services.enfusion_project_generator import EnfusionProjectGenerator
        from services.import_manifest import build_import_manifest

        children = dict(roads.ROAD_ENTITY_CHILD)
        del children["RG_Road_Asphalt_E_01"]
        monkeypatch.setattr(roads, "ROAD_ENTITY_CHILD", children)
        metadata = _metadata()
        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=metadata, road_data={"roads": _roads()},
            transformer=_IdentityTransformer(), elevation_array=None,
        )
        gen._reset_naming_state()
        layer = gen._generate_roads_layer()
        roads_block = build_import_manifest("TestMap", metadata, gen.road_splines, [])["roads"]
        # Presence first: the generators are still written.
        assert roads_block["generator_count"] >= 2
        assert "RoadEntity {" not in layer
        assert roads_block["road_count"] == 0
        assert roads_block["generators_without_road"] == roads_block["generator_count"]
        assert roads_block["roads_built_in_layer"] is False
        assert not any(s["road_in_layer"] for s in roads_block["splines"])

    def test_every_fq_reference_is_guid_qualified(self, generated):
        """A bare path silently resolves to nothing in Workbench."""
        for spline in generated["manifest"]["roads"]["splines"]:
            fq = spline["prefab_fq"]
            if fq is not None:
                assert re.fullmatch(r"\{[0-9A-F]{16}\}.+\.et", fq), f"bad fq: {fq}"


# ---------------------------------------------------------------------------
# Agreement with SETUP_GUIDE.md — the drift this file exists to prevent
# ---------------------------------------------------------------------------

class TestAgreesWithVegetationLayer:
    """#308: the forests block lists what vegetation.layer holds, and says
    in a form a tool can read that the generators are empty."""

    def test_the_fixture_has_generators_and_an_outline(self, generated):
        veg = generated["vegetation"]
        assert veg.count("SplineShapeEntity Forest_") == 3
        assert veg.count("ForestGeneratorEntity : ") == 2

    def test_spline_names_match_the_layer_exactly(self, generated):
        in_layer = re.findall(r"^SplineShapeEntity (\S+) \{", generated["vegetation"], re.M)
        listed = [f["entity"] for f in generated["manifest"]["forests"]["splines"]]
        assert len(in_layer) == 3
        assert listed == in_layer

    def test_each_generator_reference_is_the_one_in_the_layer(self, generated):
        veg = generated["vegetation"]
        splines = generated["manifest"]["forests"]["splines"]
        with_generator = [f for f in splines if f["generator_fq"]]
        assert len(with_generator) == 2
        for f in with_generator:
            block = veg[veg.index(f"SplineShapeEntity {f['entity']} {{"):]
            block = block[:block.index("\n}") + 2]
            assert f'ForestGeneratorEntity : "{f["generator_fq"]}" {{' in block
        outline = [f for f in splines if not f["generator_fq"]]
        assert [f["forest_type"] for f in outline] == ["scrub"]

    def test_counts_and_the_empty_flag(self, generated):
        forests = generated["manifest"]["forests"]
        assert forests["generator_entity_class"] == "ForestGeneratorEntity"
        assert forests["spline_count"] == 3
        assert forests["generator_count"] == 2
        assert forests["generator_count"] == generated["gen"].generator_children[
            "ForestGeneratorEntity"
        ]
        assert forests["trees_in_layer"] is False
        assert "Tree :" not in generated["vegetation"]
        verification = generated["manifest"]["verification"]
        assert verification["expected_forest_spline_count"] == 3
        assert verification["expected_forest_generator_count"] == 2

    def test_no_forests_is_a_valid_manifest(self):
        from services.import_manifest import build_import_manifest

        forests = build_import_manifest("TestMap", _metadata())["forests"]
        assert forests["spline_count"] == 0
        assert forests["generator_count"] == 0
        assert forests["splines"] == []


class TestAgreesWithSetupGuide:
    @pytest.fixture
    def guide_text(self, generated, tmp_path):
        from services.setup_guide_generator import SetupGuideGenerator

        SetupGuideGenerator("TestMap", generated["metadata"]).generate(tmp_path)
        text = (tmp_path / "SETUP_GUIDE.md").read_text(encoding="utf-8")
        assert len(text) > 2000, "guide suspiciously short"
        return text

    def test_guide_quotes_the_manifest_grid_size(self, guide_text, generated):
        faces = generated["manifest"]["terrain"]["grid_size_faces"]
        assert f"X **{faces['x']}**, Z **{faces['z']}**" in guide_text, (
            "SETUP_GUIDE's New Terrain grid size does not match the manifest"
        )

    def test_guide_quotes_the_manifest_height_scale(self, guide_text, generated):
        scale = generated["manifest"]["terrain"]["height_scale"]
        assert f"{scale:.6g}" in guide_text

    def test_guide_quotes_the_manifest_cell_size(self, guide_text, generated):
        cell = generated["manifest"]["terrain"]["cell_size_m"]
        assert f"**{cell}**" in guide_text

    def test_mask_order_matches_the_guide(self, guide_text, generated):
        """
        The guide's Step 3.4 mask table and the manifest's mask list must be
        the same surfaces in the same order.
        """
        manifest_order = [m["surface"] for m in generated["manifest"]["surfaces"]["masks"]]
        assert manifest_order, "no masks in the manifest"

        guide_order = re.findall(r"\| `surface_([a-z_]+)\.png` \|", guide_text)
        assert guide_order, "no mask table found in the guide"
        assert guide_order == manifest_order, (
            f"guide lists {guide_order}, manifest lists {manifest_order}"
        )

    def test_guide_mentions_the_manifest_file(self, guide_text):
        from config.enfusion import IMPORT_MANIFEST_FILENAME

        assert IMPORT_MANIFEST_FILENAME in guide_text, (
            "the guide should tell the user the manifest exists"
        )

    def test_default_surface_agrees(self, guide_text, generated):
        default = generated["manifest"]["surfaces"]["default_layer"]
        material = default["material_path"]
        assert material, "no default material"
        assert material.split("/")[-1] in guide_text


# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------

class TestDerivedValues:
    def test_tile_constants_cannot_drift(self):
        from config.enfusion import BLOCK_FACE_SIZE
        from config.terrain import BLOCKS_PER_TILE, TERRAIN_TILE_FACES

        assert BLOCKS_PER_TILE * BLOCK_FACE_SIZE == TERRAIN_TILE_FACES

    def test_faces_are_vertices_minus_one(self, generated):
        terrain = generated["manifest"]["terrain"]
        assert terrain["grid_size_faces"]["x"] == terrain["heightmap_vertices"]["x"] - 1
        assert terrain["grid_size_faces"]["z"] == terrain["heightmap_vertices"]["z"] - 1

    def test_size_is_faces_times_cell(self, generated):
        terrain = generated["manifest"]["terrain"]
        cell = terrain["cell_size_m"]
        assert terrain["size_m"]["x"] == pytest.approx(terrain["grid_size_faces"]["x"] * cell)
        assert terrain["size_m"]["z"] == pytest.approx(terrain["grid_size_faces"]["z"] * cell)

    def test_tiles_are_faces_over_tile_size(self, generated):
        from config.terrain import TERRAIN_TILE_FACES

        terrain = generated["manifest"]["terrain"]
        assert terrain["tiles"]["x"] == terrain["grid_size_faces"]["x"] // TERRAIN_TILE_FACES
        assert terrain["tiles"]["z"] == terrain["grid_size_faces"]["z"] // TERRAIN_TILE_FACES

    def test_axes_are_not_collapsed(self, generated):
        """Issue #197: anything that reduces the terrain to one number is a bug."""
        m = generated["manifest"]
        for block, key in [
            (m["terrain"], "grid_size_faces"),
            (m["terrain"], "size_m"),
            (m["terrain"], "heightmap_vertices"),
            (m["verification"], "terrain_grid_faces"),
        ]:
            assert block[key]["x"] != block[key]["z"], (
                f"{key} came out square for a rectangular fixture - axis collapsed"
            )

    def test_satellite_keeps_its_aspect(self, generated):
        sat = generated["manifest"]["satellite"]
        assert sat is not None
        assert sat["dimensions"]["x"] == 4096
        assert sat["dimensions"]["z"] == 2048

    def test_skipped_surfaces_are_not_listed_as_masks(self, generated):
        surfaces = generated["manifest"]["surfaces"]
        listed = {m["surface"] for m in surfaces["masks"]}
        assert "crop" in surfaces["skipped_surfaces"]
        assert "crop" not in listed, "a skipped surface must not be advertised as a mask"

    def test_every_surface_names_a_vanilla_material_resource(self, generated):
        """#305: a terrain can be built from the package alone only if each
        surface carries the {GUID}path its material list needs."""
        from tests import vanilla_resources as vr

        surfaces = generated["manifest"]["surfaces"]
        entries = [surfaces["default_layer"], *surfaces["masks"]]
        assert len(entries) > 1, "fixture has one surface: the check would be vacuous"
        assert len({e["surface"] for e in entries}) == len(entries)

        snapshot = vr.load_snapshot()["resources"]
        for entry in entries:
            resource = entry["material_resource"]
            match = re.fullmatch(r"\{([0-9A-F]{16})\}(.+\.emat)", resource or "")
            assert match, f"{entry['surface']}: no material_resource ({resource!r})"
            guid, path = match.groups()
            assert snapshot.get(path) == guid, f"{entry['surface']}: {resource} is not vanilla"
            # The same material as material_path, without the addon prefix.
            assert entry["material_path"] == "ArmaReforger/" + path

    def test_verification_counts_match_the_body(self, generated):
        m = generated["manifest"]
        assert m["verification"]["expected_mask_count"] == len(m["surfaces"]["masks"])
        assert m["verification"]["expected_road_spline_count"] == len(m["roads"]["splines"])

    def test_app_version_comes_from_config(self, generated):
        from config.enfusion import APP_VERSION

        assert generated["manifest"]["generator"]["app_version"] == APP_VERSION

    def test_timestamp_is_shared_with_metadata(self, generated):
        """Not read from the clock, so manifest and metadata.json never disagree."""
        assert (
            generated["manifest"]["generator"]["generated_at"]
            == generated["metadata"]["generated_at"]
        )


# ---------------------------------------------------------------------------
# Paths must exist in the packaged layout
# ---------------------------------------------------------------------------

class TestPathsResolveInThePackage:
    def test_every_path_exists_after_organize(self, generated, tmp_path):
        """
        Lay down the files the pipeline writes, run the real
        organize_export_structure, then require every path the manifest
        quotes to resolve.
        """
        from services.export_service import organize_export_structure

        manifest = generated["manifest"]

        # The flat pre-organize files, as the pipeline writes them.
        flat = ["heightmap.asc", "heightmap.png", "satellite_map.png"]
        flat += [f"surface_{m['surface']}.png" for m in manifest["surfaces"]["masks"]]
        flat.append(f"surface_{manifest['surfaces']['default_layer']['surface']}.png")
        flat += ["roads_reference.csv", "metadata.json"]
        for name in flat:
            (tmp_path / name).write_text("x", encoding="utf-8")

        organize_export_structure(tmp_path, "TestMap")

        quoted = [manifest["heightmap"]["asc"], manifest["heightmap"]["png"]]
        quoted += [m["mask"] for m in manifest["surfaces"]["masks"]]
        quoted.append(manifest["surfaces"]["default_layer"]["mask"])
        quoted.append(manifest["satellite"]["file"])
        quoted.append(manifest["roads"]["reference_csv"])
        quoted = [q for q in quoted if q]

        assert len(quoted) >= 6, "too few paths checked to be meaningful"
        missing = [q for q in quoted if not (tmp_path / q).exists()]
        assert not missing, f"manifest quotes paths that are not in the package: {missing}"

    def test_paths_are_relative_and_use_forward_slashes(self, generated):
        manifest = generated["manifest"]
        paths = [manifest["heightmap"]["asc"], manifest["heightmap"]["png"]]
        paths += [m["mask"] for m in manifest["surfaces"]["masks"]]
        paths = [p for p in paths if p]
        assert paths
        for p in paths:
            assert not p.startswith("/"), f"absolute path: {p}"
            assert ":" not in p, f"drive-qualified path: {p}"
            assert "\\" not in p, f"backslash in path: {p}"

    def test_sourcefiles_prefix_is_applied_once(self, generated):
        """A value that already carried a directory must not be double-prefixed."""
        from services.import_manifest import build_import_manifest

        metadata = _metadata()
        metadata["enfusion_import"]["heightmap_file"] = "Sourcefiles/heightmap.asc"
        m = build_import_manifest("TestMap", metadata, [])
        assert m["heightmap"]["asc"] == "Sourcefiles/heightmap.asc"


# ---------------------------------------------------------------------------
# Degenerate inputs must not raise
# ---------------------------------------------------------------------------

class TestRobustness:
    def test_empty_metadata_still_builds(self):
        from services.import_manifest import build_import_manifest

        m = build_import_manifest("Empty", {}, None)
        assert m["schema_version"] >= 1
        assert m["roads"]["splines"] == []
        assert m["surfaces"]["masks"] == []
        assert m["satellite"] is None

    def test_no_satellite_gives_null(self):
        from services.import_manifest import build_import_manifest

        metadata = _metadata()
        del metadata["satellite"]
        m = build_import_manifest("TestMap", metadata, [])
        assert m["satellite"] is None

    def test_no_roads_is_a_valid_manifest(self):
        from services.import_manifest import build_import_manifest

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        m = build_import_manifest("TestMap", _metadata(), [])
        assert m["roads"]["spline_count"] == 0
        assert not _validate(m, schema)

    def test_malformed_dimensions_do_not_raise(self):
        from services.import_manifest import build_import_manifest

        metadata = _metadata()
        metadata["heightmap"]["dimensions"] = "not-a-size"
        metadata["heightmap"]["terrain_grid_size"] = ""
        metadata["enfusion_import"]["recommended_settings"]["terrain_grid_size"] = ""
        m = build_import_manifest("TestMap", metadata, [])
        assert m["terrain"]["grid_size_faces"] == {"x": 0, "z": 0}

    def test_square_terrain_is_flagged_square(self):
        from services.import_manifest import build_import_manifest

        metadata = _metadata()
        metadata["heightmap"]["dimensions"] = "1025x1025"
        metadata["heightmap"]["terrain_grid_size"] = "1024x1024"
        metadata["heightmap"]["terrain_size_m"] = "2048x2048"
        m = build_import_manifest("TestMap", metadata, [])
        assert m["terrain"]["is_square"] is True

    def test_write_is_non_fatal_on_bad_output_dir(self, tmp_path):
        """A manifest we cannot write must not cost the user a finished map."""
        from services.import_manifest import write_import_manifest

        missing = tmp_path / "does" / "not" / "exist"
        assert write_import_manifest(missing, "TestMap", _metadata(), []) is None

    def test_write_produces_a_readable_file(self, tmp_path, generated):
        from config.enfusion import IMPORT_MANIFEST_FILENAME
        from services.import_manifest import write_import_manifest

        path = write_import_manifest(
            tmp_path, "TestMap", generated["metadata"],
            generated["gen"].road_splines, generated["gen"].forest_splines,
        )
        assert path is not None
        assert path.name == IMPORT_MANIFEST_FILENAME
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk == generated["manifest"]


class TestMaskImportOrder:
    """The shared helper the guide's Step 3.4 and the manifest both read."""

    def test_base_surface_is_never_a_mask(self):
        """
        grass is the filled default layer (Step 3.2), not a painted mask.
        Listing it would duplicate the base layer and contradict the Atlas 2
        rule that dirt-type surfaces composite on top of it.
        """
        from config.enfusion import SURFACE_BASE, mask_import_order

        assert SURFACE_BASE not in mask_import_order(["grass", "rock", "asphalt"])

    def test_absent_surfaces_are_dropped(self):
        from config.enfusion import mask_import_order

        out = mask_import_order(["grass", "rock"])
        assert out == ["rock"]
        assert "sand" not in out

    def test_follows_the_import_order(self):
        from config.enfusion import SURFACE_IMPORT_ORDER, mask_import_order

        assert mask_import_order(SURFACE_IMPORT_ORDER) == list(SURFACE_IMPORT_ORDER)

    def test_a_written_mask_at_zero_percent_is_still_imported(self):
        """
        #267: `water_edge` on SE_59N_16E had 30 dominant px, which rounds to
        `percentage: 0.0`, but its PNG was written (the #218 linear rule) and
        shipped. The manifest's own coverage filter dropped it, so nothing
        imported a file the ZIP carried. Presence on disk is the only test.
        """
        from config.enfusion import mask_import_order

        present = ["grass", "pine_floor", "gravel", "water_edge"]
        assert "water_edge" in present  # the case under test is in the fixture
        assert mask_import_order(present) == ["pine_floor", "gravel", "water_edge"]

    def test_coverage_is_not_an_argument_any_more(self):
        """Passing per-surface coverage positionally must not silently filter."""
        from config.enfusion import mask_import_order

        with pytest.raises(TypeError):
            mask_import_order(["rock"], {"rock": {"percentage": 0.0}})

    def test_no_default_argument_keeps_everything_present_but_grass(self):
        from config.enfusion import mask_import_order

        assert mask_import_order(["rock", "sand"]) == ["rock", "sand"]

    def test_a_non_grass_default_is_filled_not_imported(self):
        """
        The default layer is the most-covered surface, which is not always
        grass. Whatever it is, it is filled (Step 3.2) and must not also be a
        mask import — and grass, now an ordinary mask, must be imported.
        """
        from config.enfusion import mask_import_order

        present = ["grass", "pine_floor", "rock", "gravel"]
        out = mask_import_order(present, default_surface="pine_floor")
        assert "pine_floor" not in out
        assert "grass" in out, "grass has a PNG and is no longer the default"
        assert sorted(out + ["pine_floor"]) == sorted(present)

    def test_grass_goes_last_when_it_is_imported(self):
        """Atlas 2: dirt-type surfaces are imported before grass-type ones."""
        from config.enfusion import mask_import_order

        out = mask_import_order(["grass", "rock", "sand", "crop"], default_surface="rock")
        assert out[-1] == "grass"

    def test_empty_input(self):
        from config.enfusion import mask_import_order

        assert mask_import_order([]) == []
        assert mask_import_order(None) == []


class TestInGameMap:
    """#492: the exporter runs on the scenario, the one world with a map entity."""

    def test_block_names_the_scenario_and_its_map_entity(self):
        from services.import_manifest import build_import_manifest
        m = build_import_manifest("Demo", _metadata())
        block = m["in_game_map"]
        assert block["export_world"] == "Worlds/GM_Demo.ent"
        assert block["map_entity"] == {
            "class": "SCR_MapEntity",
            "layer": "Worlds/GM_Demo_Layers/default.layer",
            "prefab_fq": "{731564B66F91B107}Prefabs/World/Game/MapEntity.et",
        }
        assert block["geometry_file"] == "MapData/GM_Demo.topo"
        assert block["raster_file"] == "MapData/GM_Demo.tga"
        assert block["properties"] == {
            "geometry": "Map Geometry Data",
            "background": "Satellite background image",
        }
        assert block["water_expected"] is False

    def test_water_is_expected_once_a_lake_has_a_generator(self):
        from services.import_manifest import build_import_manifest
        meta = _metadata()
        meta["lakes"] = {"with_generator": 3, "without_level": 1}
        m = build_import_manifest("Demo", meta)
        assert m["lakes"]["with_generator"] == 3
        assert m["in_game_map"]["water_expected"] is True
