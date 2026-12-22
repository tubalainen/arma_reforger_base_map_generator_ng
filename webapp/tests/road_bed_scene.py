"""
A populated terrain for the tests that compare a rewrite of the heightmap's
road bed step with the computation it replaces: not a test module itself.

One block of 512 m repeated ``blocks`` times each way, so the same scene is a
1 km test terrain and an 8 km benchmark. Every block has a rural road each
way (ditches on a Nordic map), a street with houses and garages close enough
for the bed to reach their ground, driveways, a track, a cycleway beside the
rural road, a field ditch and a path. Across the map: a river the
north-south roads cross on bridges (the first with no road at its far end,
so its deck is held at one end only), a road on a bridge over another road,
a stream the roads cross on embankments and a path fords, and a railway with
level crossings.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

CELL = 2.0
BLOCK_M = 512.0
SLOPE = 0.29

PACK_HOUSE = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"     # 0.15 m of foundation
DEEP_HOUSE = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et"     # 4.9 m
GARAGE = "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et"   # 2.6 m


def _feature(transformer, points, props):
    return {
        "type": "Feature",
        "geometry": {
            "type": "LineString",
            "coordinates": [list(transformer.local_to_wgs84(float(x), float(z))) for x, z in points],
        },
        "properties": dict(props),
    }


def _steps(a: float, b: float, step: float = 16.0) -> list[float]:
    n = int(round((b - a) / step))
    return [a + step * i for i in range(n + 1)]


def build_scene(blocks: int = 2, seed: int = 7, houses_per_leg: int = 4):
    """The scene as a namespace: ``transformer``, ``terrain`` (float32),
    ``water`` (the mask the bed keeps off), ``blocked`` (the river),
    ``water_features``, ``roads`` (classified, WGS84), ``rails``
    (``railways.bed_features``), ``buildings``, ``field_lines`` (shapely, in
    terrain metres), ``no_ditch_land``, ``size`` and ``shape``."""
    from shapely.geometry import LineString

    from services.coordinate_transformer import CoordinateTransformer
    from services.railways import bed_features
    from services.road_processor import classify_road_features

    rng = np.random.default_rng(seed)
    side = blocks * BLOCK_M
    n = int(side / CELL) + 1
    lat_span = side / 111_320.0
    lon_span = side / (111_320.0 * np.cos(np.radians(59.0)))
    bbox = {"west": 16.0, "south": 59.0, "east": 16.0 + lon_span, "north": 59.0 + lat_span}
    transformer = CoordinateTransformer(bbox=bbox, crs="EPSG:3006", terrain_size_m=(side, side))

    rows, cols = np.mgrid[0:n, 0:n].astype(np.float32)
    x, z = cols * CELL, (n - 1 - rows) * CELL
    del rows, cols
    terrain = (
        60.0 + 0.06 * x + 0.03 * z
        + 3.0 * np.sin(x / 90.0) * np.cos(z / 70.0)
        + 0.8 * np.sin(x / 23.0 + z / 31.0)
    ).astype(np.float32)

    # The river, east-west, 48 m south of a rural road's row; the stream,
    # north-south, east of the second block's street.
    river_z = (blocks // 2) * BLOCK_M + 48.0
    stream_x = min(1, blocks - 1) * BLOCK_M + 464.0
    river_away = np.abs(z - river_z)
    terrain -= (3.0 * np.clip(1.0 - (river_away - 8.0) / 6.0, 0.0, 1.0)).astype(np.float32)
    river = river_away <= 8.0
    stream_away = np.abs(x - stream_x)
    terrain -= (1.2 * np.clip(1.0 - (stream_away - 1.0) / 3.0, 0.0, 1.0)).astype(np.float32)
    stream = stream_away <= 4.0
    water = river | stream
    # A steep fall across the street's west leg in every other block, where
    # a house and its garage stand (see below).
    for j in range(blocks):
        for k in range(j % 2, blocks, 2):
            cx, cz = j * BLOCK_M + 256.0, k * BLOCK_M + 250.0
            near = np.clip(1.0 - np.maximum(np.abs(x - cx) / 40.0, np.abs(z - cz) / 30.0), 0.0, 1.0)
            terrain += (SLOPE * (x - cx) * np.minimum(near * 4.0, 1.0)).astype(np.float32)
    del x, z, river_away, stream_away

    def wgs(points):
        return [list(transformer.local_to_wgs84(float(px), float(pz))) for px, pz in points]

    water_features = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"water_type": "stream"},
         "geometry": {"type": "LineString",
                      "coordinates": wgs([(stream_x, zz) for zz in _steps(0.0, side, 64.0)])}},
        {"type": "Feature", "properties": {"water_type": "river"},
         "geometry": {"type": "LineString",
                      "coordinates": wgs([(xx, river_z) for xx in _steps(0.0, side, 64.0)])}},
    ]}

    ways = []
    osm_id = [1000]

    def way(points, **props):
        osm_id[0] += 1
        props.setdefault("osm_id", osm_id[0])
        props.setdefault("osm_ids", [props["osm_id"]])
        ways.append(_feature(transformer, points, props))

    rail_z = 320.0
    over_k = min(1, blocks - 1)                     # the row of the road over a road
    for k in range(blocks):
        # A rural road east-west: every north-south road shares a point.
        way([(xx, k * BLOCK_M + 96.0) for xx in _steps(16.0, side - 16.0)],
            highway="tertiary", surface="asphalt")
    for j in range(blocks):
        road_x = j * BLOCK_M + 128.0
        south = [(road_x, zz) for zz in _steps(16.0, river_z - 16.0)]
        north = [(road_x, zz) for zz in _steps(river_z + 16.0, side - 16.0)]
        # The bridge over the river; at the first road nothing meets its
        # far end.
        way([(road_x, river_z - 16.0), (road_x, river_z), (road_x, river_z + 16.0)],
            highway="unclassified", surface="asphalt", bridge="yes")
        if j == blocks - 1 and blocks > 1:
            # One road on a bridge over the rural road of row ``over_k``.
            cross = over_k * BLOCK_M + 96.0
            part = south if cross < river_z else north
            below = [p for p in part if p[1] <= cross - 32.0] + [(road_x, cross - 24.0)]
            above = [(road_x, cross + 24.0)] + [p for p in part if p[1] >= cross + 32.0]
            way(below, highway="unclassified", surface="asphalt")
            way([(road_x, cross - 24.0), (road_x, cross + 24.0)],
                highway="unclassified", surface="asphalt", bridge="yes")
            way(above, highway="unclassified", surface="asphalt")
            way(north if part is south else south, highway="unclassified", surface="asphalt")
        else:
            way(south, highway="unclassified", surface="asphalt")
            if j > 0 or blocks == 1:
                way(north, highway="unclassified", surface="asphalt")
    buildings = []
    field_lines = []
    for j in range(blocks):
        for k in range(blocks):
            ox, oz = j * BLOCK_M, k * BLOCK_M
            # The street: north from the rural road, east, and back to it.
            west = [(ox + 256.0, zz) for zz in _steps(oz + 96.0, oz + 272.0)]
            top = [(xx, oz + 272.0) for xx in _steps(ox + 256.0, ox + 416.0)]
            east = [(ox + 416.0, oz + 272.0 - 16.0 * i) for i in range(12)]
            way(west, highway="residential", surface="asphalt")
            way(top, highway="residential", surface="asphalt")
            way(east, highway="residential", surface="asphalt")
            # Houses and garages along both legs, near enough for the bed.
            for leg_x, sign in ((ox + 256.0, -1.0), (ox + 416.0, 1.0)):
                for i in range(houses_per_leg):
                    hz = oz + 128.0 + 36.0 * i + float(rng.uniform(-3.0, 3.0))
                    off = float(rng.uniform(9.0, 15.0))
                    prefab = PACK_HOUSE if i % 3 else DEEP_HOUSE
                    for b_x, b_z, b_prefab in (
                        (leg_x + sign * off, hz, prefab),
                        (leg_x + sign * (off - 1.0), hz + 11.0, GARAGE),
                    ):
                        lon, lat = transformer.local_to_wgs84(b_x, b_z)
                        buildings.append({
                            "center": [lon, lat], "enfusion_prefab": b_prefab,
                            "rotation_deg": float(rng.choice([0.0, 0.0, 90.0, 17.0])),
                            "building_type": "house", "name": "", "osm_id": len(buildings) + 1,
                        })
                    if i % 2 == 0:
                        # A driveway from the street to the house.
                        way([(leg_x, hz), (leg_x + sign * (off - 4.0), hz)],
                            highway="service", service="driveway")
            # A track east from the north-south road, north of the railway.
            way([(ox + 128.0 + 16.0 * i, oz + 400.0 + 6.0 * np.sin(i / 3.0)) for i in range(20)],
                highway="track", surface="gravel")
            # A farm out in the field, where no bed and no ditch comes.
            for b_x, b_z, b_prefab in ((ox + 50.0, oz + 220.0, PACK_HOUSE), (ox + 62.0, oz + 236.0, DEEP_HOUSE)):
                lon, lat = transformer.local_to_wgs84(b_x, b_z)
                buildings.append({
                    "center": [lon, lat], "enfusion_prefab": b_prefab, "rotation_deg": 30.0,
                    "building_type": "house", "name": "", "osm_id": len(buildings) + 1,
                })
            if (j + k) % 2 == 0:
                # A garage whose ground the bed moves as one until the house
                # beside it keeps its own: only the second lay harms it.
                for b_x, b_prefab in ((ox + 256.0 - 13.0, PACK_HOUSE), (ox + 256.0 - 3.5, GARAGE)):
                    lon, lat = transformer.local_to_wgs84(b_x, oz + 250.0)
                    buildings.append({
                        "center": [lon, lat], "enfusion_prefab": b_prefab, "rotation_deg": 0.0,
                        "building_type": "house", "name": "", "osm_id": len(buildings) + 1,
                    })
            # A cycleway beside the rural road (#637).
            way([(xx, oz + 96.0 - 8.0) for xx in _steps(ox + 160.0, ox + 240.0)],
                highway="cycleway", surface="asphalt")
            # A ditch between two fields, across the track.
            field_lines.append(LineString([(ox + 300.0, oz + 350.0), (ox + 330.0, oz + 430.0),
                                           (ox + 420.0, oz + 480.0)]))
    # A path that fords the stream, north of the track's row in every row.
    for k in range(blocks):
        pz = k * BLOCK_M + 448.0
        way([(xx, pz) for xx in _steps(stream_x - 64.0, stream_x + 64.0, 8.0)],
            highway="path", surface="ground")

    roads = classify_road_features({"type": "FeatureCollection", "features": ways}, None, "SE")
    # The railway, east-west through the first row, sharing a point with
    # every north-south road (level crossings).
    rail_points = [(xx, rail_z) for xx in _steps(16.0, side - 16.0)]
    rails = bed_features({"type": "FeatureCollection", "features": [
        _feature(transformer, rail_points,
                 {"railway": "rail", "bridge": "no", "tunnel": "no", "rail_kind": "line"}),
    ]})
    # Urban land round the first block's street: no ditch there.
    no_ditch_land = np.zeros((n, n), dtype=bool)
    r0, r1 = n - 1 - int(300.0 / CELL), n - 1 - int(80.0 / CELL)
    no_ditch_land[r0:r1, int(230.0 / CELL):int(300.0 / CELL)] = True
    return SimpleNamespace(
        transformer=transformer, terrain=terrain, water=water, blocked=river,
        water_features=water_features, roads=roads, rails=rails, buildings=buildings,
        field_lines=field_lines, no_ditch_land=no_ditch_land, size=(side, side), shape=(n, n),
        river_z=river_z, stream_x=stream_x,
    )


def run_bed_step(scene, job=None):
    """``heightmap_generator``'s bridge plan, stream crossings and road bed
    step on a fresh copy of the scene's plans. Returns a namespace of
    everything the step gives back and changes."""
    import services.heightmap_generator as hg

    bridges, _ = hg._plan_bridges_step(scene.roads, scene.transformer, job, scene.water_features)
    crossings, open_mask = hg._stream_crossings_step(
        scene.roads, scene.water_features, scene.transformer, scene.shape, CELL,
        scene.water, scene.blocked, job, rail_features=scene.rails, bridges=bridges,
    )
    field_out: dict = {}
    bedded, stats, flat, street_flat, ditch, entrances = hg._road_bed_step(
        scene.terrain, scene.roads, scene.transformer, CELL, scene.water, job,
        buildings=scene.buildings, no_ditch_land=scene.no_ditch_land, open_mask=open_mask,
        rail_features=scene.rails, bridges=bridges, field_ditches=scene.field_lines,
        field_out=field_out, water_features_wgs84=scene.water_features,
        crossing_blocked=scene.blocked,
    )
    return SimpleNamespace(
        bedded=bedded, stats=stats, flat=flat, street_flat=street_flat, ditch=ditch,
        entrances=entrances, field_out=field_out, bridges=bridges, crossings=crossings,
        open_mask=open_mask,
    )
