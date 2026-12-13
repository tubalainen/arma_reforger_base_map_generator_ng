"""#420: short service stubs are painted, not built.

Lillehammer wrote 9,877 road splines, 5,142 of them `service`, and
Workbench's road build took ~18 minutes. The owner's rule (2026-12-13): a
service way with a free end, shorter than 50 m, not on a bridge, gets no
spline, but keeps its paint, road bed and tree clearance.
"""

from __future__ import annotations

import pytest

# ~1 m per 1e-5 degree of latitude.
LAT_M = 1.0 / 111_320.0


def _way(osm_id, a, b, highway="service", **tags):
    """A way from (east m, north m) ``a`` to ``b``, near 0/0."""
    props = {"osm_id": osm_id, "highway": highway, "surface": "asphalt"}
    props.update(tags)
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "LineString",
        "coordinates": [[a[0] * LAT_M, a[1] * LAT_M], [b[0] * LAT_M, b[1] * LAT_M]]}}


def _network():
    """A road east-west, with service ways off it."""
    return [
        _way(1, (0, 0), (100, 0), highway="residential"),
        _way(2, (100, 0), (300, 0), highway="residential"),
        _way(10, (100, 0), (100, 30)),                          # stub, 30 m
        _way(11, (200, 0), (200, 60)),                          # stub, 60 m
        _way(12, (250, 0), (250, 20), bridge="yes"),            # bridge stub
        _way(13, (500, 500), (520, 500)),                       # isolated, 20 m
        _way(14, (0, 0), (0, 40)),                              # joined both ends:
        _way(15, (0, 40), (100, 0), highway="residential"),     #  ... to this one
        _way(16, (300, 0), (300, 20), highway="residential"),   # not service
    ]


def test_which_ways_are_painted_only():
    from services.road_processor import paint_only_stubs

    feats = _network()
    flagged = {feats[i]["properties"]["osm_id"] for i in paint_only_stubs(feats)}
    assert flagged == {10, 13}


def test_process_roads_flags_them_and_keeps_every_road():
    from services.road_processor import build_network, process_roads

    fc = {"type": "FeatureCollection", "features": _network()}
    roads = process_roads(build_network(fc, None, "NO"), "NO")["roads"]
    flagged = {i for r in roads if r["paint_only"] for i in (r.get("osm_ids") or [r["osm_id"]])}
    assert flagged == {10, 13}
    assert any(not r["paint_only"] for r in roads)                    # presence


def _layer_road(idx, paint_only):
    return {
        "osm_id": 1000 + idx, "name": f"R{idx}", "highway_type": "service",
        "surface": "asphalt", "width_m": 4.0, "built_width_m": 4.0,
        "is_bridge": False, "is_tunnel": False, "paint_only": paint_only,
        "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow",
        "spline_points": [{"x": 1.0 + idx * 0.1, "y": 1.0, "z": 0},
                          {"x": 1.0 + idx * 0.1, "y": 1.03, "z": 0}],
        "point_count": 2,
    }


def test_the_layer_writes_no_spline_but_keeps_the_ground_clear():
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from tests.test_enfusion_roads_layer import _IdentityTransformer, _metadata_for_4km_terrain

    gen = EnfusionProjectGenerator(
        map_name="TestMap", metadata=_metadata_for_4km_terrain(),
        road_data={"roads": [_layer_road(0, False), _layer_road(1, True)]},
        transformer=_IdentityTransformer(), elevation_array=None,
    )
    gen._reset_naming_state()
    out = gen._generate_roads_layer()
    assert out.count("SplineShapeEntity ") == 1
    assert "R0" in out and "R1" not in out
    assert gen.road_stubs_paint_only == 1
    assert len(gen._clear_ground) == 2


@pytest.mark.parametrize("length,flagged", [(49.0, True), (51.0, False)])
def test_the_limit_is_50_m(length, flagged):
    from services.road_processor import paint_only_stubs

    feats = [_way(1, (0, 0), (200, 0), highway="residential"),
             _way(2, (100, 0), (100, length))]
    assert (1 in paint_only_stubs(feats)) is flagged
