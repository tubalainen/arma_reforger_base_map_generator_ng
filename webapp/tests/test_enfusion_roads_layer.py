"""
Tests for the roads layer.

Each road spline carries its ``RoadGeneratorEntity`` child (#314), in the
form Workbench itself saves:

    SplineShapeEntity Road_x {
     coords …
     Points { … }
     {
      RoadGeneratorEntity : "{GUID}PrefabLibrary/…/RG_….et" {
       coords 0.000 0.000 0.000
       AdjustHeightMap 0
      }
     }
    }

v1.1.0 nested a child too and the World Editor stalled at 4 % on world
load (reverted in v1.2.3). That child was ``${addon GUID}<path that does not
exist> { … }``: no class, no child block, the addon GUID. The guard against
that form stays (no ``${`` anywhere).

Also pinned: the ``_simplify_local_polyline`` vertex cap that protects the
loader from multi-thousand-point OSM ways.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))


class _IdentityTransformer:
    """Multiplies WGS84 lon/lat by 1000 to get terrain-local x/z metres."""

    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def _metadata_for_4km_terrain() -> dict:
    return {
        "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
        "elevation": {
            "min_elevation_m": 0,
            "max_elevation_m": 100,
            "height_scale": 0.03125,
            "height_offset": 0,
        },
        "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
    }


def _road(idx: int, prefab: str, name: str = "") -> dict:
    """Build a synthetic road entry resembling road_processor.process_roads output."""
    return {
        "osm_id": 1000 + idx,
        "name": name,
        "highway_type": "primary",
        "surface": "asphalt",
        "width_m": 6.0,
        "is_bridge": False,
        "is_tunnel": False,
        "enfusion_prefab": prefab,
        "spline_points": [
            {"x": 1.0, "y": 1.0, "z": 0},
            {"x": 1.5, "y": 1.5, "z": 0},
            {"x": 2.0, "y": 2.0, "z": 0},
        ],
        "point_count": 3,
    }


@pytest.fixture
def make_generator():
    """Build an EnfusionProjectGenerator with the identity transformer."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    def _make(roads):
        gen = EnfusionProjectGenerator(
            map_name="TestMap",
            metadata=_metadata_for_4km_terrain(),
            road_data={"roads": roads},
            transformer=_IdentityTransformer(),
            elevation_array=None,
        )
        # In production the namer is initialised inside generate_all; tests
        # call _generate_roads_layer directly, so seed the state manually.
        gen._reset_naming_state()
        return gen

    return _make


class TestRoadsLayerSplineOnly:
    def test_road_emits_spline_with_prefab_in_comment(self, make_generator):
        gen = make_generator([_road(0, "RG_Road_Asphalt_E_01", name="E39")])
        out = gen._generate_roads_layer()

        # v1.4.0 — entities are now named from the OSM ref/name.
        assert "SplineShapeEntity Road_E39_Asphalt {" in out
        # Comment surfaces the road name, prefab name, paints, and the
        # fully-qualified `{guid}path.et` form (the latter sourced from
        # Atlas 2's SCR_SHPPrefabDataList, p. 12).
        assert "// E39" in out
        assert "prefab: RG_Road_Asphalt_E_01" in out
        assert "paints: asphalt" in out
        assert "fq: {02AF8C5A31EC3A53}PrefabLibrary/DefaultLibrary/Generators/Roads/Asphalt/RG_Road_Asphalt_E_01.et" in out

    def test_unknown_prefab_is_normalized_in_comment(self, make_generator):
        from config.roads import KNOWN_ROAD_PREFABS

        # Legacy fabricated name from v1.3.x — must be snapped to a canonical
        # Atlas 2 prefab before reaching the .layer file.
        gen = make_generator([_road(0, "RG_Road_Asphalt_99m")])
        out = gen._generate_roads_layer()

        assert "RG_Road_Asphalt_99m" not in out
        matched = [p for p in KNOWN_ROAD_PREFABS if f"prefab: {p}" in out]
        assert len(matched) == 1, (
            f"Expected exactly one known prefab in comment; found {matched}"
        )

    def test_no_nested_guid_reference_inside_splines(self, make_generator):
        """
        Regression guard for the v1.1.0 hang: no ``${...}`` instance line
        may appear inside any ``SplineShapeEntity Road_*`` body.
        """
        gen = make_generator([
            _road(0, "RG_Road_Asphalt_E_01"),
            _road(1, "RG_TrailGravel_01"),
            _road(2, "RG_TrailDirt_01"),
        ])
        out = gen._generate_roads_layer()

        assert out.count("SplineShapeEntity Road_") == 3
        # Workbench rejects nested ${guid}path.et inside SplineShapeEntity —
        # the .layer must contain zero such tokens.
        assert "${" not in out

    def test_every_road_carries_its_generator_child(self, make_generator):
        """#314: presence first, on a populated layer, then the form."""
        import re
        from config.roads import fully_qualified_road_prefab

        prefabs = ["RG_Road_Asphalt_E_01", "RG_TrailGravel_01", "RG_TrailDirt_01"]
        gen = make_generator([_road(i, p) for i, p in enumerate(prefabs)])
        out = gen._generate_roads_layer()

        assert out.count("SplineShapeEntity Road_") == 3
        children = re.findall(
            r'^  RoadGeneratorEntity : "(\{[0-9A-F]{16}\}[^"]+\.et)" \{$', out, re.M,
        )
        assert children == [fully_qualified_road_prefab(p) for p in prefabs]
        # The anonymous child block sits after Points, inside the spline, and
        # (#353) carries the road built, in the form Workbench saves (§11.41),
        # (#589) with the spline's explicit tangents on every point.
        tangents = (
            '       Data {\n'
            '        SplinePointData SplinePointData {\n'
            '         InTangent 1000.000 0.000 1000.000\n'
            '         OutTangent 1000.000 0.000 1000.000\n'
            '        }\n'
            '       }\n'
        )
        block = (
            ' }\n'
            ' {\n'
            f'  RoadGeneratorEntity : "{fully_qualified_road_prefab(prefabs[0])}" {{\n'
            '   coords 0.000 0.000 0.000\n'
            '   AdjustHeightMap 0\n'
            '   {\n'
            '    RoadEntity {\n'
            '     ID "556C655491CDCD64"\n'
            '     SplinePoints {\n'
            '      ShapePoint "{556C6554868CB1B0}" {\n'
            '       Position 0.000 0.000 0.000\n'
            + tangents +
            '      }\n'
            '      ShapePoint "{556C6554868CB0CE}" {\n'
            '       Position 1000.000 0.000 1000.000\n'
            + tangents +
            '      }\n'
            '     }\n'
            '     IsClosedSpline 0\n'
            '     Width 12\n'
            '    }\n'
            '   }\n'
            '  }\n'
            ' }\n'
            '}'
        )
        assert block in out
        assert gen.generator_children == {"RoadGeneratorEntity": 3}
        assert all(s["generator_in_layer"] for s in gen.road_splines)
        assert all(s["road_in_layer"] for s in gen.road_splines)
        # What the guide is written from (metadata["road_generators"]).
        assert gen.road_generator_summary() == {
            "splines": 3, "generators": 3, "roads_built": 3,
        }
        # Never the v1.1.0 form.
        assert "${" not in out
        assert "58D0FB3206B6F859" not in out
        assert "Prefabs/WEGenerators/Roads" not in out

    def test_header_says_the_roads_are_built(self, make_generator):
        gen = make_generator([_road(0, "RG_Road_Asphalt_E_01")])
        out = gen._generate_roads_layer()
        assert out.startswith(
            "// Roads: 1 splines, 1 with a RoadGeneratorEntity,\n"
            "// 1 of them with the road built (a RoadEntity under the generator).\n"
        )
        assert out.count("    RoadEntity {\n") == 1
        assert "load empty" not in out

    def test_a_generator_without_a_known_road_child_loads_empty(
        self, make_generator, monkeypatch,
    ):
        """#353: a prefab whose RoadEntity child ID is not known keeps its
        generator, written empty (a wrong ID loads a road with no material),
        and the header, the spline and the summary say so."""
        from config import roads

        children = dict(roads.ROAD_ENTITY_CHILD)
        del children["RG_TrailDirt_01"]
        monkeypatch.setattr(roads, "ROAD_ENTITY_CHILD", children)
        gen = make_generator([
            _road(0, "RG_Road_Asphalt_E_01"),
            _road(1, "RG_TrailDirt_01"),
        ])
        out = gen._generate_roads_layer()
        # Presence first: the known one is built.
        assert out.count("    RoadEntity {\n") == 1
        assert out.count("  RoadGeneratorEntity : ") == 2
        assert "// 1 generator(s) load empty" in out
        flags = {s["prefab"]: s["road_in_layer"] for s in gen.road_splines}
        assert flags == {"RG_Road_Asphalt_E_01": True, "RG_TrailDirt_01": False}
        assert gen.road_generator_summary()["roads_built"] == 1

    def test_road_ids_are_the_prefab_childs_and_unique_point_names(
        self, make_generator,
    ):
        """#353: every RoadEntity ID is its prefab's child ID; point names
        past the prefab's two are unique in the layer and stable."""
        import re
        from config.roads import ROAD_ENTITY_CHILD

        road = _road(0, "RG_TrailGravel_01")
        road["spline_points"] = [
            {"x": 1.0 + k / 50, "y": 1.0 + (k % 2) / 50, "z": 0} for k in range(6)
        ]
        other = _road(1, "RG_TrailGravel_01")
        other["spline_points"] = [
            {"x": 1.3 + (k % 2) / 50, "y": 1.2 + k / 50, "z": 0} for k in range(6)
        ]
        gen = make_generator([road, other])
        out = gen._generate_roads_layer()
        ids = re.findall(r'^     ID "(\w+)"$', out, re.M)
        assert ids == [ROAD_ENTITY_CHILD["RG_TrailGravel_01"][0]] * 2
        names = re.findall(r'^      ShapePoint "\{(\w{16})\}" \{$', out, re.M)
        assert len(names) == 12
        first_two = list(ROAD_ENTITY_CHILD["RG_TrailGravel_01"][1])
        assert names[:2] == first_two and names[6:8] == first_two
        rest = names[2:6] + names[8:]
        assert len(set(rest)) == 8
        again = make_generator([road, other])._generate_roads_layer()
        assert again == out


    def test_prefab_without_guid_keeps_the_outline_only(self, make_generator, monkeypatch):
        from config import roads

        guids = dict(roads.PREFAB_GUIDS)
        del guids["RG_TrailDirt_01"]
        monkeypatch.setattr(roads, "PREFAB_GUIDS", guids)
        gen = make_generator([
            _road(0, "RG_Road_Asphalt_E_01"),
            _road(1, "RG_TrailDirt_01"),
        ])
        out = gen._generate_roads_layer()

        assert out.count("SplineShapeEntity Road_") == 2
        assert out.count("RoadGeneratorEntity :") == 1
        assert [s["generator_in_layer"] for s in gen.road_splines] == [True, False]
        assert gen.road_generator_summary() == {
            "splines": 2, "generators": 1, "roads_built": 1,
        }
        assert "1 spline(s) have no generator" in out

    def test_no_road_data_emits_friendly_comment(self):
        from services.enfusion_project_generator import EnfusionProjectGenerator
        gen = EnfusionProjectGenerator(
            map_name="TestMap",
            metadata=_metadata_for_4km_terrain(),
            road_data=None,
            transformer=_IdentityTransformer(),
        )
        # Roads layer is generated as part of generate_all; reset the namer
        # state manually for the standalone-call path the test uses.
        gen._reset_naming_state()
        out = gen._generate_roads_layer()
        assert "SplineShapeEntity" not in out
        assert "no road data" in out.lower()

    def test_road_with_too_few_points_skipped(self, make_generator):
        bad = _road(0, "RG_Road_Asphalt_E_01")
        bad["spline_points"] = [{"x": 1.0, "y": 1.0, "z": 0}]  # only 1 point
        gen = make_generator([bad])
        out = gen._generate_roads_layer()
        assert "SplineShapeEntity" not in out


class TestRoadsLayerVertexCap:
    """A long OSM way must be simplified to <= MAX_SPLINE_POINTS vertices
    so the World Editor doesn't choke on 'Loading entity data...'."""

    def test_long_road_capped_to_max_spline_points(self, make_generator):
        from config.enfusion import MAX_SPLINE_POINTS

        # 3000 collinear points across a 4 km terrain — RDP collapses easy.
        n = 3000
        long_road = _road(0, "RG_Road_Asphalt_E_01", name="LongRoad")
        long_road["spline_points"] = [
            {"x": 0.001 + (i / (n - 1)) * 3.998, "y": 1.0, "z": 0}
            for i in range(n)
        ]
        long_road["point_count"] = n

        gen = make_generator([long_road])
        out = gen._generate_roads_layer()

        sp_count = out.count("ShapePoint sp_")
        assert sp_count <= MAX_SPLINE_POINTS, (
            f"Road spline emitted {sp_count} points; "
            f"expected <= MAX_SPLINE_POINTS ({MAX_SPLINE_POINTS})"
        )
        assert sp_count >= 2

    def test_short_road_passes_through_unchanged(self, make_generator):
        # v1.4.4 — simplification now ALWAYS runs (previously gated on
        # len > MAX_SPLINE_POINTS), so collinear points get collapsed.
        # The default fixture has 3 collinear points → use a road with a
        # genuine corner to confirm meaningful geometry survives.
        road = _road(0, "RG_Road_Asphalt_E_01")
        road["spline_points"] = [
            {"x": 1.0, "y": 1.0, "z": 0},
            {"x": 2.0, "y": 1.0, "z": 0},  # corner — 90° turn
            {"x": 2.0, "y": 2.0, "z": 0},
        ]
        road["point_count"] = 3
        gen = make_generator([road])
        out = gen._generate_roads_layer()
        # All 3 points survive because the middle vertex is a true corner,
        # not a collinear filler. Confirms simplification doesn't over-cull.
        assert out.count("ShapePoint sp_") == 3


class _HillTransformer:
    """Identity transformer that puts the road over a hill.

    Elevation follows a sine wave along x so the polyline has real vertical
    structure — the situation issue #161 describes, where a spline with too
    few control points cuts into rising ground and flies over the dip.
    """

    def transform_points(self, points, elevation_array=None):
        import math

        out = []
        for p in points:
            x = round(p["x"] * 1000, 3)
            out.append({
                "x": x,
                "y": round(20.0 * math.sin(x / 200.0), 3),
                "z": round(p["y"] * 1000, 3),
            })
        return out


class TestRoadsFollowTerrain:
    """Issue #161: control points must be kept where the ground moves under
    the road, not only where the road turns in plan view."""

    def _hill_generator(self, road):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="TestMap",
            metadata=_metadata_for_4km_terrain(),
            road_data={"roads": [road]},
            transformer=_HillTransformer(),
            elevation_array=None,
        )
        gen._reset_naming_state()
        return gen

    def _straight_road_over_hill(self, n=400):
        road = _road(0, "RG_Road_Asphalt_E_01", name="HillRoad")
        road["spline_points"] = [
            {"x": 0.001 + (i / (n - 1)) * 3.998, "y": 1.0, "z": 0}
            for i in range(n)
        ]
        road["point_count"] = n
        return road

    def test_vertical_structure_keeps_control_points(self):
        """A road that is dead straight in plan view but rides over hills must
        NOT collapse to two points — the pre-#161 XZ-only simplifier did."""
        gen = self._hill_generator(self._straight_road_over_hill())
        out = gen._generate_roads_layer()
        sp_count = out.count("ShapePoint sp_")
        assert sp_count > 10, (
            f"straight-but-hilly road collapsed to {sp_count} points; the "
            f"spline would cut through the terrain"
        )

    def test_a_long_road_keeps_its_tolerances_and_is_chunked(self, monkeypatch):
        """#689: a road whose simplified line is over MAX_SPLINE_POINTS is not
        simplified again on loosened tolerances (2x .. 32x, for the whole
        road: a 2.6 km path hung 0.45 m over a stream on SE_59N_15E). It keeps
        every point the set tolerances keep and is chunked into splines of at
        most MAX_SPLINE_POINTS that share their boundary vertex."""
        import math

        import services.enfusion_project_generator as epg
        from config.enfusion import MAX_SPLINE_POINTS

        class Ripples(_HillTransformer):
            def transform_points(self, points, elevation_array=None):
                out = super().transform_points(points, elevation_array)
                for q in out:
                    q["y"] = round(2.0 * math.sin(q["x"] / 15.0), 3)
                return out

        road = self._straight_road_over_hill(n=3000)
        gen = self._hill_generator(road)
        gen.transformer = Ripples()
        local = gen.transformer.transform_points(road["spline_points"])
        strict = epg.EnfusionProjectGenerator._simplify_road_polyline(local, max_pts=len(local))
        assert len(strict) > MAX_SPLINE_POINTS          # the case: over the cap at the set tolerances
        out = gen._generate_roads_layer()
        parts = out.count("SplineShapeEntity ")
        points = out.count("ShapePoint sp_")
        assert parts > 1
        # Every kept point is written; the parts share their boundary vertex.
        assert points >= len(strict) + parts - 1
        for block in out.split("SplineShapeEntity ")[1:]:
            assert block.count("ShapePoint sp_") <= MAX_SPLINE_POINTS

    def test_simplified_spline_stays_within_vertical_tolerance(self):
        """Every dropped point must leave the spline within tolerance of the
        real ground height."""
        from config.roads import ROAD_VERTICAL_TOLERANCE_M
        from services.enfusion_project_generator import EnfusionProjectGenerator

        pts = []
        for i in range(300):
            x = i * 10.0
            pts.append({"x": x, "y": 20.0 * __import__("math").sin(x / 200.0),
                        "z": 0.0})

        kept = EnfusionProjectGenerator._simplify_road_polyline(pts)
        kept_by_x = {round(p["x"], 3): p["y"] for p in kept}

        # Walk the original points and check each against the chord between
        # its surrounding kept points.
        kept_xs = sorted(kept_by_x)
        worst = 0.0
        for p in pts:
            x = p["x"]
            lo = max((k for k in kept_xs if k <= x), default=kept_xs[0])
            hi = min((k for k in kept_xs if k >= x), default=kept_xs[-1])
            if hi == lo:
                continue
            t = (x - lo) / (hi - lo)
            interp = kept_by_x[lo] + t * (kept_by_x[hi] - kept_by_x[lo])
            worst = max(worst, abs(p["y"] - interp))
        assert worst <= ROAD_VERTICAL_TOLERANCE_M * 1.5, (
            f"spline deviates {worst:.2f} m from the ground"
        )

    def test_long_road_is_chunked_with_a_shared_vertex(self):
        """Chunks must share their boundary vertex so there is no gap — the
        'onaturlig söm' in #161."""
        from services.enfusion_project_generator import EnfusionProjectGenerator

        pts = [{"x": float(i), "y": 0.0, "z": 0.0} for i in range(450)]
        chunks = EnfusionProjectGenerator._chunk_polyline(pts, max_pts=200)

        assert len(chunks) == 3
        assert all(len(c) <= 200 for c in chunks)
        for a, b in zip(chunks, chunks[1:]):
            assert a[-1] == b[0], "adjacent chunks must share their end vertex"
        # No points lost or duplicated beyond the shared vertices.
        total = sum(len(c) for c in chunks) - (len(chunks) - 1)
        assert total == len(pts)

    def test_chunked_road_parts_are_named_and_commented(self):
        road = self._straight_road_over_hill(n=3000)
        gen = self._hill_generator(road)
        out = gen._generate_roads_layer()
        if "_part1" in out:
            assert "_part2" in out
            assert "shares its end vertex" in out

    def test_short_polyline_is_not_chunked(self):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        pts = [{"x": float(i), "y": 0.0, "z": 0.0} for i in range(10)]
        assert EnfusionProjectGenerator._chunk_polyline(pts, max_pts=200) == [pts]


class TestRoadEntityLines:
    """#353: the built road's block on its own."""

    def test_form_as_workbench_saves_it(self):
        from config.roads import road_entity_lines

        lines = road_entity_lines(
            "RG_Road_Asphalt_E_01_Narrow", ["0.000 0.000 0.000", "1.000 0.000 2.000"],
            6.0, "Road_X",
        )
        assert lines == [
            "{",
            " RoadEntity {",
            '  ID "556C6554AF23997E"',
            "  SplinePoints {",
            '   ShapePoint "{556C6554868CB1B0}" {',
            "    Position 0.000 0.000 0.000",
            "   }",
            '   ShapePoint "{556C6554868CB0CE}" {',
            "    Position 1.000 0.000 2.000",
            "   }",
            "  }",
            "  IsClosedSpline 0",
            "  Width 6",
            " }",
            "}",
        ]

    def test_only_a_return_to_the_first_point_is_left_out(self):
        """Measured on 2 774 engine builds: a later point equal to the first
        is dropped (a loop back to the start), any other repeat is kept."""
        from config.roads import road_entity_lines

        a, b, c = "0.000 0.000 0.000", "4.000 0.000 6.000", "9.000 0.000 1.000"
        lines = road_entity_lines("RG_TrailDirt_01", [a, b, a, c, b], 1.75, "R")
        positions = [l.split("Position ")[1] for l in lines if "Position" in l]
        assert positions == [a, b, c, b]

    def test_unknown_prefab_or_bad_width_writes_nothing(self):
        import math
        from config.roads import road_entity_lines

        pts = ["0.000 0.000 0.000", "1.000 0.000 0.000"]
        assert road_entity_lines("RG_Road_Asphalt_E_01", pts, 12.0, "R")
        assert road_entity_lines("RG_Not_A_Road", pts, 12.0, "R") is None
        assert road_entity_lines("RG_Road_Asphalt_E_01", pts, math.nan, "R") is None
        assert road_entity_lines("RG_Road_Asphalt_E_01", pts, 0.0, "R") is None
        assert road_entity_lines("RG_Road_Asphalt_E_01", [], 12.0, "R") is None

    def test_every_catalogued_prefab_has_its_road_child(self):
        """A prefab the emitter can write but whose child is unknown would
        load empty again: the two tables must cover the same prefabs."""
        from config.roads import PREFAB_GUIDS, ROAD_ENTITY_CHILD, ROAD_GENERATOR_ONLY

        # Only the 60 m runway is written as a generator alone (#425).
        assert ROAD_GENERATOR_ONLY == {"RG_Runway_60m"}
        assert set(ROAD_ENTITY_CHILD) == set(PREFAB_GUIDS) - ROAD_GENERATOR_ONLY
        # A runway child has no points of its own to keep the names of.
        assert all(
            len(cid) == 16 and len(names) == (0 if name.startswith("RG_Runway_") else 2)
            for name, (cid, names) in ROAD_ENTITY_CHILD.items()
        )


# ---------------------------------------------------------------------------
# #632: no road generator levels the ground again
# ---------------------------------------------------------------------------

def _generator_blocks(layer: str) -> dict[str, str]:
    """Each spline's generator block (from ``RoadGeneratorEntity :`` on), by
    spline name."""
    blocks = {}
    for body in layer.split("SplineShapeEntity ")[1:]:
        if "RoadGeneratorEntity :" in body:
            blocks[body.split(" ", 1)[0]] = body.split("RoadGeneratorEntity :", 1)[1]
    return blocks


_ALL_ROAD_KINDS = [
    "RG_Road_Asphalt_E_01", "RG_Road_Asphalt_E_01_DashedLine",
    "RG_Road_Asphalt_E_01_Narrow", "RG_Road_Dirt_01", "RG_Road_Dirt_02",
    "RG_Road_Forest_01", "RG_TrailDirt_01", "RG_TrailGravel_01",
]


def _roads_of_every_kind() -> list[dict]:
    roads = [_road(i, prefab) for i, prefab in enumerate(_ALL_ROAD_KINDS)]
    # A narrow asphalt road with its own RoadWidth (#323), as on the map the
    # setting was tested on.
    narrow = _road(len(roads), "RG_Road_Asphalt_E_01_Narrow")
    narrow["built_width_m"] = 5.0
    return roads + [narrow]


class TestNoRoadGeneratorLevelsTheGround:
    """#632: the heightmap carries every road's bed, and the generator's own
    flatter moved it again when the road was rebuilt (0.174 m along a main
    road at a junction, Workbench 2026-12-19). Every road generator is
    written with AdjustHeightMap 0: roads, tracks and trails alike."""

    def test_every_generator_carries_adjust_height_map_0(self, make_generator):
        import re

        gen = make_generator(_roads_of_every_kind())
        layer = gen._generate_roads_layer()
        blocks = _generator_blocks(layer)
        # Presence first: a generator under every spline, one with RoadWidth.
        assert len(blocks) == len(_ALL_ROAD_KINDS) + 1
        assert layer.count("RoadGeneratorEntity :") == len(blocks)
        assert sum("RoadWidth" in b for b in blocks.values()) == 1
        for name, block in blocks.items():
            # Exactly once, right after the generator's coords and before
            # RoadWidth and the built road: the form tested (and the order
            # Workbench saves a generator's properties in).
            assert block.count("AdjustHeightMap") == 1, name
            assert re.match(
                r' "\{[0-9A-F]{16}\}[^"]+\.et" \{\n'
                r"   coords 0\.000 0\.000 0\.000\n"
                r"   AdjustHeightMap 0\n"
                r"(   RoadWidth [0-9.]+\n)?"
                r"   \{\n"
                r"    RoadEntity \{\n",
                block,
            ), name
        assert layer.count("AdjustHeightMap 0") == len(blocks)
        assert gen.roads_flatter_off == len(blocks) and gen.roads_flatter_kept == 0
        # The manifest says so for every spline.
        assert len(gen.road_splines) == len(blocks)
        assert not any(s["adjust_height_map"] for s in gen.road_splines)

    @pytest.mark.parametrize("elevation", [
        {"road_flatten": False, "road_bed": None},   # the switch off (#324)
        {"road_flatten": True, "road_bed": None},    # the bed step failed
    ])
    def test_a_heightmap_without_the_bed_keeps_the_prefabs_flatter(
        self, make_generator, elevation,
    ):
        """No bed in the heightmap: only Workbench's flatter levels the
        ground under the roads, so the prefab's AdjustHeightMap 1 stays."""
        gen = make_generator(_roads_of_every_kind())
        gen.metadata["elevation"].update(elevation)
        layer = gen._generate_roads_layer()
        assert layer.count("RoadGeneratorEntity :") == len(_ALL_ROAD_KINDS) + 1
        assert "AdjustHeightMap" not in layer
        assert all(s["adjust_height_map"] for s in gen.road_splines)
        assert gen.roads_flatter_kept == len(gen.road_splines)

    def test_a_bed_in_the_heightmap_is_said_by_its_stats(self, make_generator):
        gen = make_generator(_roads_of_every_kind())
        gen.metadata["elevation"].update({"road_flatten": True, "road_bed": {"roads": 9}})
        layer = gen._generate_roads_layer()
        assert layer.count("AdjustHeightMap 0") == layer.count("RoadGeneratorEntity :") > 0

    def test_a_bridge_way_without_a_deck_keeps_the_prefabs_flatter(self, make_generator):
        """The bed step leaves a bridge way out; without a deck its road lies
        on ground only Workbench levels."""
        roads = _roads_of_every_kind()
        roads[0]["is_bridge"] = True
        gen = make_generator(roads)
        layer = gen._generate_roads_layer()
        blocks = _generator_blocks(layer)
        assert len(blocks) == len(roads)
        kept = [name for name, block in blocks.items() if "AdjustHeightMap" not in block]
        assert len(kept) == 1
        flags = {s["entity"]: s["adjust_height_map"] for s in gen.road_splines}
        assert [name for name, on in flags.items() if on] == kept

    def _path_bridge(self, make_generator, highway, fords):
        roads = _roads_of_every_kind()
        roads[0]["is_bridge"] = True
        roads[0]["highway_type"] = highway
        gen = make_generator(roads)
        gen.metadata["elevation"]["road_bed"] = {"roads": 9, **fords}
        layer = gen._generate_roads_layer()
        blocks = _generator_blocks(layer)
        assert len(blocks) == len(roads)                 # presence
        kept = [name for name, block in blocks.items() if "AdjustHeightMap" not in block]
        flags = {s["entity"]: s["adjust_height_map"] for s in gen.road_splines}
        assert [name for name, on in flags.items() if on] == kept
        return gen, kept

    @pytest.mark.parametrize("highway", ["path", "footway", "bridleway", "steps"])
    def test_a_path_bridge_lies_on_the_bed_the_heightmap_gave_it(self, make_generator, highway):
        """#668: a path's bridge gets no deck (#601) and is laid on the
        ground, as a ford through a small stream. The heightmap carries its
        bed, so its generator carries 0 like every other."""
        gen, kept = self._path_bridge(make_generator, highway, {"fords": {"crossings": 0}})
        assert kept == []
        assert gen.path_bridges_on_ground == 1

    def test_not_on_a_map_whose_ford_step_did_not_run(self, make_generator):
        """No ``fords`` in the bed's stats (the step failed, or an older
        heightmap): the bed left the bridge way out, the prefab's 1 stays."""
        gen, kept = self._path_bridge(make_generator, "path", {})
        assert len(kept) == 1 and gen.path_bridges_on_ground == 0
        gen, kept = self._path_bridge(make_generator, "path", {"fords": None})
        assert len(kept) == 1

    def test_a_path_gets_its_points_through_a_ford(self, make_generator):
        """#668: the generator adds the ford's points to the path's own
        spline, and to no other road."""
        import numpy as np

        def layer(fords, highway):
            road = _road(0, "RG_Road_Dirt_01")
            road["highway_type"] = highway
            gen = make_generator([road])
            gen.transformer.terrain_size_m = (4096.0, 4096.0)
            gen.elevation_array = np.zeros((2049, 2049), dtype=np.float32)
            gen.cell_size = 2.0
            gen.path_fords = fords
            out = gen._generate_roads_layer()
            return gen, out.count("ShapePoint")

        ford = [{"x": 1500.0, "z": 1500.0, "reach_m": 12.0, "bridge": False}]
        plain, before = layer([], "path")
        assert before >= 2 and plain.road_points_at_fords == 0
        gen, after = layer(ford, "path")
        assert gen.road_points_at_fords > 4
        assert after > before
        gen, same = layer(ford, "primary")
        assert gen.road_points_at_fords == 0 and same == before

    def test_not_a_road_bridge_without_a_deck(self, make_generator):
        gen, kept = self._path_bridge(make_generator, "track", {"fords": {"crossings": 0}})
        assert len(kept) == 1 and gen.path_bridges_on_ground == 0


class TestSetupGuideOnTheRoadFlatter:
    """#632: the guide says the roads carry the setting off, and to switch it
    on for a road moved by hand."""

    def _phase(self, elevation):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = _metadata_for_4km_terrain()
        metadata["elevation"].update(elevation)
        gen = SetupGuideGenerator("TestMap", metadata)
        return gen._road_flatter_line(), gen._road_flatter_paragraph()

    def test_said_on_a_map_with_the_bed(self):
        line, paragraph = self._phase({"road_bed": {"roads": 3}})
        assert line == "\n   AdjustHeightMap 0"
        assert "The road generators carry `AdjustHeightMap 0`" in paragraph
        assert "switch Adjust Height Map on for that road" in paragraph
        assert "bridge deck" in paragraph

    def test_not_said_on_a_map_without_the_bed(self):
        assert self._phase({"road_flatten": False, "road_bed": None}) == ("", "")
